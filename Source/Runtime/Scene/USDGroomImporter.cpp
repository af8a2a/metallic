#include "Runtime/Scene/USDGroomImporter.h"

#include "Runtime/Scene/GroomBuilder.h"
#include "ml.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>

#if defined(METALLIC_HAS_OPENUSD) && METALLIC_HAS_OPENUSD
#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/tf/errorMark.h"
#include "pxr/base/tf/token.h"
#include "pxr/base/vt/array.h"
#include "pxr/usd/usd/primFlags.h"
#include "pxr/usd/usd/primRange.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usd/usdGeom/basisCurves.h"
#include "pxr/usd/usdGeom/mesh.h"
#include "pxr/usd/usdGeom/metrics.h"
#include "pxr/usd/usdGeom/primvar.h"
#include "pxr/usd/usdGeom/primvarsAPI.h"
#include "pxr/usd/usdGeom/tokens.h"
#include "pxr/usd/usdGeom/xformCache.h"
#endif

namespace metallic::scene {
namespace {

std::string toLowerAscii(std::string_view input)
{
    std::string out(input.size(), '\0');
    for (size_t i = 0; i < input.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(input[i])));
    }
    return out;
}

float4x4 stageConversionMatrix(std::string_view upAxis, double stageMetersPerUnit)
{
    float4x4 axis = float4x4::Identity();
    if (upAxis == "Z" || upAxis == "z") {
        axis = float4x4(
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, -1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f);
    }
    else if (upAxis == "X" || upAxis == "x") {
        axis = float4x4(
            0.0f, -1.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f);
    }
    const float metersPerUnit =
        (std::isfinite(stageMetersPerUnit) && stageMetersPerUnit > 0.0) ? static_cast<float>(stageMetersPerUnit) : 1.0f;
    float4x4 scale;
    scale.SetupByScale(float3(metersPerUnit, metersPerUnit, metersPerUnit));
    return axis * scale;
}

float3 transformPoint3(const float4x4& m, const float3& p)
{
    const float4 v = m * float4(p.x, p.y, p.z, 1.0f);
    return float3(v.x, v.y, v.z);
}

float computeUniformScale(const float4x4& m)
{
    const float4 c0 = m * float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float4 c1 = m * float4(0.0f, 1.0f, 0.0f, 0.0f);
    const float4 c2 = m * float4(0.0f, 0.0f, 1.0f, 0.0f);
    const float sx = length(float3(c0.x, c0.y, c0.z));
    const float sy = length(float3(c1.x, c1.y, c1.z));
    const float sz = length(float3(c2.x, c2.y, c2.z));
    return std::max((sx + sy + sz) / 3.0f, 1e-6f);
}

float3 transformNormal3(const float4x4& m, const float3& n)
{
    const float4 c0v = m * float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float4 c1v = m * float4(0.0f, 1.0f, 0.0f, 0.0f);
    const float4 c2v = m * float4(0.0f, 0.0f, 1.0f, 0.0f);
    const float3 c0(c0v.x, c0v.y, c0v.z);
    const float3 c1(c1v.x, c1v.y, c1v.z);
    const float3 c2(c2v.x, c2v.y, c2v.z);
    float3 n0 = cross(c1, c2);
    float3 n1 = cross(c2, c0);
    float3 n2 = cross(c0, c1);
    if (dot(c0, n0) < 0.0f) {
        n0 = -n0;
        n1 = -n1;
        n2 = -n2;
    }
    const float3 out = n0 * n.x + n1 * n.y + n2 * n.z;
    const float len2 = dot(out, out);
    return (std::isfinite(len2) && len2 > 1e-12f) ? (out * (1.0f / std::sqrt(len2))) : float3(0.0f, 0.0f, 1.0f);
}

struct RawUsdBasisCurves {
    std::string primPath;
    std::string name;
    std::string type = "linear";   // "linear" or "cubic"
    std::string basis = "bezier";  // "bezier", "bspline", "catmullRom"
    std::string wrap = "nonperiodic"; // "nonperiodic", "periodic", "pinned"
    float4x4 worldTransform = float4x4::Identity();
    bool isGuide = false;
    std::vector<int32_t> curveVertexCounts;
    std::vector<float3> points;
    std::vector<float> widths;
    std::string widthsInterpolation = "vertex";
    std::vector<float3> normals;
    std::vector<float> opacities;
    std::vector<int32_t> groupIds;
};

struct RawUsdMesh {
    std::string primPath;
    float4x4 worldTransform = float4x4::Identity();
    std::vector<float3> points;
    std::vector<int32_t> faceVertexCounts;
    std::vector<int32_t> faceVertexIndices;
};

struct RawUsdGroomStage {
    std::string upAxis = "Y";
    double metersPerUnit = 1.0;
    std::vector<RawUsdBasisCurves> curves;
    std::vector<RawUsdMesh> meshes;
};

void evaluateCubicWeights(std::string_view basis, float t, float (&w)[4])
{
    const float t2 = t * t;
    const float t3 = t2 * t;
    if (basis == "bspline") {
        const float omt = 1.0f - t;
        w[0] = (omt * omt * omt) / 6.0f;
        w[1] = (3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f;
        w[2] = (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f;
        w[3] = t3 / 6.0f;
    }
    else if (basis == "catmullRom") {
        w[0] = (-t3 + 2.0f * t2 - t) * 0.5f;
        w[1] = (3.0f * t3 - 5.0f * t2 + 2.0f) * 0.5f;
        w[2] = (-3.0f * t3 + 4.0f * t2 + t) * 0.5f;
        w[3] = (t3 - t2) * 0.5f;
    }
    else {
        // bezier
        const float omt = 1.0f - t;
        w[0] = omt * omt * omt;
        w[1] = 3.0f * omt * omt * t;
        w[2] = 3.0f * omt * t2;
        w[3] = t3;
    }
}

void evaluateSingleCurve(
    const RawUsdBasisCurves& batch,
    size_t curveIdx,
    size_t ptOffset,
    size_t ptCount,
    const float4x4& combinedTransform,
    float radiusScale,
    const UsdGroomImportOptions& options,
    std::vector<StrandPoint>& outPoints)
{
    outPoints.clear();
    if (ptCount < 2u || ptOffset + ptCount > batch.points.size()) {
        return;
    }

    std::vector<float3> cvs(ptCount);
    std::vector<float> radii(ptCount, options.defaultRadius);
    for (size_t i = 0; i < ptCount; ++i) {
        cvs[i] = transformPoint3(combinedTransform, batch.points[ptOffset + i]);
        float r = options.defaultRadius;
        if (!batch.widths.empty()) {
            if (batch.widthsInterpolation == "constant" || batch.widths.size() == 1u) {
                r = batch.widths[0] * 0.5f * radiusScale;
            }
            else if (batch.widthsInterpolation == "uniform" && curveIdx < batch.widths.size()) {
                r = batch.widths[curveIdx] * 0.5f * radiusScale;
            }
            else if (ptOffset + i < batch.widths.size()) {
                r = batch.widths[ptOffset + i] * 0.5f * radiusScale;
            }
        }
        radii[i] = (std::isfinite(r) && r > 1e-6f) ? r : options.defaultRadius;
    }

    auto appendPointFiltered = [&](const float3& pos, float radius) {
        if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) ||
            !std::isfinite(radius) || radius <= 0.0f) {
            return;
        }
        if (!outPoints.empty()) {
            const auto& prev = outPoints.back().position;
            const float dx = pos.x - prev[0];
            const float dy = pos.y - prev[1];
            const float dz = pos.z - prev[2];
            if (dx * dx + dy * dy + dz * dz <= 1e-12f) {
                return;
            }
        }
        const std::array<float, 3> p{pos.x, pos.y, pos.z};
        outPoints.push_back(StrandPoint{p, p, radius});
    };

    const bool isCubic = (batch.type == "cubic");
    if (!isCubic) {
        for (size_t i = 0; i < ptCount; ++i) {
            appendPointFiltered(cvs[i], radii[i]);
        }
        if (batch.wrap == "periodic" && ptCount >= 3u) {
            appendPointFiltered(cvs[0], radii[0]);
        }
        return;
    }

    // Cubic BasisCurves evaluation (bezier / bspline / catmullRom, including pinned phantom endpoints).
    const bool isBezier = (batch.basis == "bezier");
    const size_t vstep = isBezier ? 3u : 1u;
    std::vector<float3> evalCvs = cvs;
    std::vector<float> evalRadii = radii;

    if (!isBezier && batch.wrap == "pinned" && evalCvs.size() >= 2u) {
        const float3 pFront = evalCvs[0] * 2.0f - evalCvs[1];
        const float3 pBack = evalCvs.back() * 2.0f - evalCvs[evalCvs.size() - 2u];
        const float rFront = std::max(evalRadii[0] * 2.0f - evalRadii[1], 1e-5f);
        const float rBack = std::max(evalRadii.back() * 2.0f - evalRadii[evalRadii.size() - 2u], 1e-5f);
        evalCvs.insert(evalCvs.begin(), pFront);
        evalCvs.push_back(pBack);
        evalRadii.insert(evalRadii.begin(), rFront);
        evalRadii.push_back(rBack);
    }

    if (evalCvs.size() < 4u) {
        for (size_t i = 0; i < cvs.size(); ++i) {
            appendPointFiltered(cvs[i], radii[i]);
        }
        return;
    }

    const uint32_t subdivs = std::clamp(options.cubicSubdivisionsPerSegment, 1u, 16u);
    const size_t spanCount = (evalCvs.size() - 4u) / vstep + 1u;
    for (size_t span = 0; span < spanCount; ++span) {
        const size_t base = span * vstep;
        if (base + 3u >= evalCvs.size()) {
            break;
        }
        const uint32_t startStep = (span == 0u) ? 0u : 1u;
        for (uint32_t step = startStep; step <= subdivs; ++step) {
            const float t = float(step) / float(subdivs);
            float w[4]{};
            evaluateCubicWeights(batch.basis, t, w);
            const float3 pos =
                evalCvs[base + 0u] * w[0] +
                evalCvs[base + 1u] * w[1] +
                evalCvs[base + 2u] * w[2] +
                evalCvs[base + 3u] * w[3];
            const float r = std::max(
                evalRadii[base + 0u] * w[0] +
                    evalRadii[base + 1u] * w[1] +
                    evalRadii[base + 2u] * w[2] +
                    evalRadii[base + 3u] * w[3],
                1e-5f);
            appendPointFiltered(pos, r);
        }
    }
}

#if defined(METALLIC_HAS_OPENUSD) && METALLIC_HAS_OPENUSD
PXR_NAMESPACE_USING_DIRECTIVE

float4x4 toMetallicMatrix(const GfMatrix4d& matrix)
{
    float4x4 result;
    for (size_t row = 0; row < 4; ++row) {
        for (size_t col = 0; col < 4; ++col) {
            result.a[col * 4u + row] = static_cast<float>(matrix[col][row]);
        }
    }
    return result;
}

bool extractWithOpenUsd(
    const std::filesystem::path& usdPath,
    RawUsdGroomStage& outStage,
    std::string& warning,
    std::string& error)
{
    TfErrorMark errorMark;
    UsdStageRefPtr stage = UsdStage::Open(usdPath.string());
    if (!stage) {
        error = "OpenUSD failed to open stage: " + usdPath.string();
        for (const auto& e : errorMark) {
            error += " | " + e.GetCommentary();
        }
        errorMark.Clear();
        return false;
    }

    outStage.upAxis = UsdGeomGetStageUpAxis(stage).GetString();
    outStage.metersPerUnit = UsdGeomGetStageMetersPerUnit(stage);
    UsdGeomXformCache xformCache(UsdTimeCode::Default());

    for (const UsdPrim& prim : stage->Traverse(UsdTraverseInstanceProxies())) {
        if (prim.IsA<UsdGeomBasisCurves>()) {
            UsdGeomBasisCurves curves(prim);
            RawUsdBasisCurves batch;
            batch.primPath = prim.GetPath().GetString();
            batch.name = prim.GetName().GetString();
            batch.worldTransform = toMetallicMatrix(xformCache.GetLocalToWorldTransform(prim));

            TfToken typeTok, basisTok, wrapTok;
            if (curves.GetTypeAttr().Get(&typeTok)) { batch.type = typeTok.GetString(); }
            if (curves.GetBasisAttr().Get(&basisTok)) { batch.basis = basisTok.GetString(); }
            if (curves.GetWrapAttr().Get(&wrapTok)) { batch.wrap = wrapTok.GetString(); }

            VtIntArray counts;
            VtVec3fArray pts;
            curves.GetCurveVertexCountsAttr().Get(&counts);
            curves.GetPointsAttr().Get(&pts);
            batch.curveVertexCounts.assign(counts.begin(), counts.end());
            batch.points.reserve(pts.size());
            for (const GfVec3f& p : pts) {
                batch.points.emplace_back(p[0], p[1], p[2]);
            }

            VtFloatArray widths;
            if (curves.GetWidthsAttr().Get(&widths) && !widths.empty()) {
                batch.widths.assign(widths.begin(), widths.end());
                batch.widthsInterpolation = curves.GetWidthsInterpolation().GetString();
            }

            VtVec3fArray normals;
            if (curves.GetNormalsAttr().Get(&normals) && !normals.empty()) {
                batch.normals.reserve(normals.size());
                for (const GfVec3f& n : normals) {
                    batch.normals.emplace_back(n[0], n[1], n[2]);
                }
            }

            UsdGeomPrimvarsAPI primvars(prim);
            if (UsdGeomPrimvar guidePv = primvars.GetPrimvar(TfToken("groom_guide"))) {
                int gVal = 0;
                bool gBool = false;
                if (guidePv.Get(&gVal)) { batch.isGuide = (gVal != 0); }
                else if (guidePv.Get(&gBool)) { batch.isGuide = gBool; }
            }
            if (UsdAttribute customGuide = prim.GetAttribute(TfToken("groom:guide"))) {
                bool gBool = false;
                if (customGuide.Get(&gBool)) { batch.isGuide = gBool; }
            }
            if (!batch.isGuide && toLowerAscii(batch.name).find("guide") != std::string::npos) {
                batch.isGuide = true;
            }

            if (UsdGeomPrimvar opPv = primvars.GetPrimvar(TfToken("displayOpacity"))) {
                VtFloatArray ops;
                if (opPv.Get(&ops)) { batch.opacities.assign(ops.begin(), ops.end()); }
            }
            if (UsdGeomPrimvar grpPv = primvars.GetPrimvar(TfToken("groom_group_id"))) {
                VtIntArray grps;
                if (grpPv.Get(&grps)) { batch.groupIds.assign(grps.begin(), grps.end()); }
            }

            outStage.curves.push_back(std::move(batch));
        }
        else if (prim.IsA<UsdGeomMesh>()) {
            UsdGeomMesh mesh(prim);
            RawUsdMesh rawMesh;
            rawMesh.primPath = prim.GetPath().GetString();
            rawMesh.worldTransform = toMetallicMatrix(xformCache.GetLocalToWorldTransform(prim));

            VtVec3fArray pts;
            VtIntArray faceCounts, faceIndices;
            mesh.GetPointsAttr().Get(&pts);
            mesh.GetFaceVertexCountsAttr().Get(&faceCounts);
            mesh.GetFaceVertexIndicesAttr().Get(&faceIndices);
            rawMesh.points.reserve(pts.size());
            for (const GfVec3f& p : pts) {
                rawMesh.points.emplace_back(p[0], p[1], p[2]);
            }
            rawMesh.faceVertexCounts.assign(faceCounts.begin(), faceCounts.end());
            rawMesh.faceVertexIndices.assign(faceIndices.begin(), faceIndices.end());
            if (!rawMesh.points.empty() && !rawMesh.faceVertexCounts.empty()) {
                outStage.meshes.push_back(std::move(rawMesh));
            }
        }
    }

    for (const auto& e : errorMark) {
        if (!warning.empty()) { warning += '\n'; }
        warning += e.GetCommentary();
    }
    errorMark.Clear();
    return true;
}

#else

// Standards-compliant built-in .usda (USD ASCII) BasisCurves & Mesh parser used when
// OpenUSD binary libraries are disabled (METALLIC_HAS_OPENUSD=0).
class UsdaGroomParser {
public:
    explicit UsdaGroomParser(std::string source) : src_(std::move(source)) {}

    bool parse(RawUsdGroomStage& stage, std::string& error)
    {
        skipWhitespaceAndComments();
        if (!startsWith("#usda")) {
            // Check raw text before comment skip: #usda header is a line comment in USDA!
            if (src_.find("#usda") == std::string::npos) {
                error = "File does not contain a valid #usda ASCII header";
                return false;
            }
        }
        pos_ = 0u;
        // Skip header line
        skipToNextLine();
        skipWhitespaceAndComments();

        // Optional stage metadata block: (...)
        if (peek() == '(') {
            if (!parseStageMetadata(stage, error)) {
                return false;
            }
        }

        // Top-level prim definitions
        while (pos_ < src_.size()) {
            skipWhitespaceAndComments();
            if (pos_ >= src_.size()) {
                break;
            }
            if (!parsePrim(stage, "", float4x4::Identity(), error)) {
                return false;
            }
        }
        return true;
    }

private:
    char peek(size_t offset = 0u) const
    {
        return (pos_ + offset < src_.size()) ? src_[pos_ + offset] : '\0';
    }

    bool startsWith(std::string_view token) const
    {
        return src_.compare(pos_, token.size(), token) == 0;
    }

    void skipToNextLine()
    {
        while (pos_ < src_.size() && src_[pos_] != '\n') {
            ++pos_;
        }
        if (pos_ < src_.size() && src_[pos_] == '\n') {
            ++pos_;
        }
    }

    void skipWhitespaceAndComments()
    {
        while (pos_ < src_.size()) {
            if (std::isspace(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
            else if (src_[pos_] == '#') {
                skipToNextLine();
            }
            else if (src_[pos_] == '/' && peek(1u) == '/') {
                skipToNextLine();
            }
            else if (src_[pos_] == '/' && peek(1u) == '*') {
                pos_ += 2u;
                while (pos_ + 1u < src_.size() && !(src_[pos_] == '*' && src_[pos_ + 1u] == '/')) {
                    ++pos_;
                }
                if (pos_ + 1u < src_.size()) {
                    pos_ += 2u;
                }
            }
            else {
                break;
            }
        }
    }

    bool readQuotedString(std::string& out)
    {
        skipWhitespaceAndComments();
        if (peek() != '"') {
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size() && src_[pos_] != '"') {
            if (src_[pos_] == '\\' && pos_ + 1u < src_.size()) {
                ++pos_;
            }
            out.push_back(src_[pos_++]);
        }
        if (peek() != '"') {
            return false;
        }
        ++pos_;
        return true;
    }

    std::string readIdentifier()
    {
        skipWhitespaceAndComments();
        const size_t start = pos_;
        while (pos_ < src_.size()) {
            const unsigned char ch = static_cast<unsigned char>(src_[pos_]);
            if (std::isalnum(ch) || ch == '_' || ch == ':' || ch == '[' || ch == ']') {
                ++pos_;
            }
            else {
                break;
            }
        }
        return src_.substr(start, pos_ - start);
    }

    bool readDouble(double& out)
    {
        skipWhitespaceAndComments();
        const char* start = src_.c_str() + pos_;
        char* end = nullptr;
        out = std::strtod(start, &end);
        if (end == start) {
            return false;
        }
        pos_ = size_t(end - src_.c_str());
        return true;
    }

    bool readInt(int32_t& out)
    {
        skipWhitespaceAndComments();
        const char* start = src_.c_str() + pos_;
        char* end = nullptr;
        const long val = std::strtol(start, &end, 10);
        if (end == start) {
            return false;
        }
        out = static_cast<int32_t>(val);
        pos_ = size_t(end - src_.c_str());
        return true;
    }

    bool readVec3(float3& out)
    {
        skipWhitespaceAndComments();
        if (peek() != '(') {
            return false;
        }
        ++pos_;
        double x = 0.0, y = 0.0, z = 0.0;
        if (!readDouble(x)) { return false; }
        skipWhitespaceAndComments();
        if (peek() == ',') { ++pos_; }
        if (!readDouble(y)) { return false; }
        skipWhitespaceAndComments();
        if (peek() == ',') { ++pos_; }
        if (!readDouble(z)) { return false; }
        skipWhitespaceAndComments();
        if (peek() != ')') { return false; }
        ++pos_;
        out = float3(float(x), float(y), float(z));
        return true;
    }

    bool readIntArray(std::vector<int32_t>& out)
    {
        skipWhitespaceAndComments();
        if (peek() != '[') { return false; }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            skipWhitespaceAndComments();
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            int32_t v = 0;
            if (!readInt(v)) { return false; }
            out.push_back(v);
            skipWhitespaceAndComments();
            if (peek() == ',') { ++pos_; }
        }
        return false;
    }

    bool readFloatArray(std::vector<float>& out)
    {
        skipWhitespaceAndComments();
        if (peek() != '[') { return false; }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            skipWhitespaceAndComments();
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            double v = 0.0;
            if (!readDouble(v)) { return false; }
            out.push_back(float(v));
            skipWhitespaceAndComments();
            if (peek() == ',') { ++pos_; }
        }
        return false;
    }

    bool readVec3Array(std::vector<float3>& out)
    {
        skipWhitespaceAndComments();
        if (peek() != '[') { return false; }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            skipWhitespaceAndComments();
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            float3 v{};
            if (!readVec3(v)) { return false; }
            out.push_back(v);
            skipWhitespaceAndComments();
            if (peek() == ',') { ++pos_; }
        }
        return false;
    }

    void skipBalanced(char openCh, char closeCh)
    {
        if (peek() != openCh) {
            return;
        }
        int depth = 0;
        bool inQuotes = false;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"' && (pos_ < 2u || src_[pos_ - 2u] != '\\')) {
                inQuotes = !inQuotes;
            }
            else if (!inQuotes) {
                if (c == openCh) { ++depth; }
                else if (c == closeCh) {
                    --depth;
                    if (depth <= 0) {
                        return;
                    }
                }
            }
        }
    }

    void skipAttributeValue()
    {
        skipWhitespaceAndComments();
        if (peek() == '[') {
            skipBalanced('[', ']');
        }
        else if (peek() == '(') {
            skipBalanced('(', ')');
        }
        else if (peek() == '"') {
            std::string dummy;
            (void)readQuotedString(dummy);
        }
        else {
            while (pos_ < src_.size() && src_[pos_] != '\n' && src_[pos_] != '}' && src_[pos_] != '(') {
                ++pos_;
            }
        }
        skipWhitespaceAndComments();
        if (peek() == '(') {
            skipBalanced('(', ')');
        }
    }

    bool parseStageMetadata(RawUsdGroomStage& stage, std::string& error)
    {
        ++pos_; // skip '('
        while (pos_ < src_.size()) {
            skipWhitespaceAndComments();
            if (peek() == ')') {
                ++pos_;
                return true;
            }
            const std::string key = readIdentifier();
            if (key.empty()) {
                error = "Unexpected token in USDA stage metadata";
                return false;
            }
            skipWhitespaceAndComments();
            if (peek() != '=') {
                skipToNextLine();
                continue;
            }
            ++pos_;
            if (key == "upAxis") {
                std::string axis;
                if (readQuotedString(axis)) {
                    stage.upAxis = axis;
                }
            }
            else if (key == "metersPerUnit") {
                double mpu = 1.0;
                if (readDouble(mpu) && std::isfinite(mpu) && mpu > 0.0) {
                    stage.metersPerUnit = mpu;
                }
            }
            else {
                skipAttributeValue();
            }
        }
        error = "Unterminated USDA stage metadata block";
        return false;
    }

    bool parseAttributeMetadataInterpolation(std::string& outInterp)
    {
        skipWhitespaceAndComments();
        if (peek() != '(') {
            return false;
        }
        const size_t start = pos_;
        skipBalanced('(', ')');
        const std::string meta = src_.substr(start, pos_ - start);
        const size_t idx = meta.find("interpolation");
        if (idx == std::string::npos) {
            return false;
        }
        const size_t q1 = meta.find('"', idx);
        if (q1 == std::string::npos) {
            return false;
        }
        const size_t q2 = meta.find('"', q1 + 1u);
        if (q2 == std::string::npos) {
            return false;
        }
        outInterp = meta.substr(q1 + 1u, q2 - q1 - 1u);
        return true;
    }

    bool parsePrim(
        RawUsdGroomStage& stage,
        const std::string& parentPath,
        const float4x4& parentWorld,
        std::string& error)
    {
        skipWhitespaceAndComments();
        const std::string spec = readIdentifier();
        if (spec != "def" && spec != "over" && spec != "class") {
            error = "Expected USD prim specifier ('def'/'over'/'class'), got '" + spec + "'";
            return false;
        }
        skipWhitespaceAndComments();
        std::string primType;
        if (peek() != '"') {
            primType = readIdentifier();
        }
        std::string primName;
        if (!readQuotedString(primName)) {
            error = "Expected quoted USD prim name";
            return false;
        }
        skipWhitespaceAndComments();
        if (peek() == '(') {
            skipBalanced('(', ')');
        }
        skipWhitespaceAndComments();
        if (peek() != '{') {
            error = "Expected '{' opening body for USD prim '" + primName + "'";
            return false;
        }
        ++pos_; // skip '{'

        const std::string primPath = parentPath + "/" + primName;
        float4x4 localTransform = float4x4::Identity();
        bool hasTranslate = false;
        bool hasScale = false;
        float3 translateVec(0.0f, 0.0f, 0.0f);
        float3 scaleVec(1.0f, 1.0f, 1.0f);

        RawUsdBasisCurves curvesBatch;
        curvesBatch.primPath = primPath;
        curvesBatch.name = primName;
        if (toLowerAscii(primName).find("guide") != std::string::npos) {
            curvesBatch.isGuide = true;
        }
        RawUsdMesh meshData;
        meshData.primPath = primPath;

        // Parse prim body (attributes + nested child prims).
        std::vector<size_t> childStartOffsets;
        while (pos_ < src_.size()) {
            skipWhitespaceAndComments();
            if (peek() == '}') {
                ++pos_;
                break;
            }
            const size_t stmtStart = pos_;
            const std::string tok0 = readIdentifier();
            if (tok0 == "def" || tok0 == "over" || tok0 == "class") {
                // Rewind and parse child after computing this prim's worldTransform.
                pos_ = stmtStart;
                // Compute worldTransform lazily once parent attributes precede children;
                // in USDA, attributes are declared before child prims.
                float4x4 worldMat = parentWorld;
                if (hasTranslate || hasScale) {
                    float4x4 tMat = float4x4::Identity();
                    tMat.SetupByTranslation(translateVec);
                    float4x4 sMat = float4x4::Identity();
                    sMat.SetupByScale(scaleVec);
                    worldMat = parentWorld * (tMat * sMat);
                }
                else {
                    worldMat = parentWorld * localTransform;
                }
                if (!parsePrim(stage, primPath, worldMat, error)) {
                    return false;
                }
                continue;
            }

            // Attribute statement: [custom] [uniform] <type> <attrName> = <value> [(metadata)]
            std::string attrType = tok0;
            if (attrType == "custom" || attrType == "uniform" || attrType == "varying") {
                attrType = readIdentifier();
            }
            if (attrType == "uniform" || attrType == "varying") {
                attrType = readIdentifier();
            }
            const std::string attrName = readIdentifier();
            skipWhitespaceAndComments();
            if (peek() != '=') {
                // Relationship or declaration without value
                skipToNextLine();
                continue;
            }
            ++pos_; // skip '='

            if (attrName == "xformOp:translate") {
                if (readVec3(translateVec)) { hasTranslate = true; }
                else { skipAttributeValue(); }
            }
            else if (attrName == "xformOp:scale") {
                if (readVec3(scaleVec)) { hasScale = true; }
                else { skipAttributeValue(); }
            }
            else if (primType == "BasisCurves") {
                if (attrName == "type") {
                    (void)readQuotedString(curvesBatch.type);
                }
                else if (attrName == "basis") {
                    (void)readQuotedString(curvesBatch.basis);
                }
                else if (attrName == "wrap") {
                    (void)readQuotedString(curvesBatch.wrap);
                }
                else if (attrName == "curveVertexCounts") {
                    if (!readIntArray(curvesBatch.curveVertexCounts)) {
                        error = "Failed parsing curveVertexCounts on " + primPath;
                        return false;
                    }
                }
                else if (attrName == "points") {
                    if (!readVec3Array(curvesBatch.points)) {
                        error = "Failed parsing points on " + primPath;
                        return false;
                    }
                }
                else if (attrName == "widths") {
                    if (!readFloatArray(curvesBatch.widths)) {
                        error = "Failed parsing widths on " + primPath;
                        return false;
                    }
                    (void)parseAttributeMetadataInterpolation(curvesBatch.widthsInterpolation);
                }
                else if (attrName == "normals") {
                    if (!readVec3Array(curvesBatch.normals)) {
                        error = "Failed parsing normals on " + primPath;
                        return false;
                    }
                }
                else if (attrName == "primvars:groom_guide" || attrName == "groom:guide") {
                    skipWhitespaceAndComments();
                    if (startsWith("true")) {
                        curvesBatch.isGuide = true;
                        pos_ += 4u;
                    }
                    else if (startsWith("false")) {
                        curvesBatch.isGuide = false;
                        pos_ += 5u;
                    }
                    else {
                        int32_t v = 0;
                        if (readInt(v)) { curvesBatch.isGuide = (v != 0); }
                        else { skipAttributeValue(); }
                    }
                }
                else if (attrName == "primvars:displayOpacity" || attrName == "primvars:opacity") {
                    if (!readFloatArray(curvesBatch.opacities)) {
                        double op = 1.0;
                        if (readDouble(op)) { curvesBatch.opacities.push_back(float(op)); }
                        else { skipAttributeValue(); }
                    }
                }
                else if (attrName == "primvars:groom_group_id") {
                    if (!readIntArray(curvesBatch.groupIds)) {
                        skipAttributeValue();
                    }
                }
                else {
                    skipAttributeValue();
                }
                skipWhitespaceAndComments();
                if (peek() == '(') {
                    skipBalanced('(', ')');
                }
            }
            else if (primType == "Mesh") {
                if (attrName == "points") {
                    if (!readVec3Array(meshData.points)) {
                        error = "Failed parsing Mesh points on " + primPath;
                        return false;
                    }
                }
                else if (attrName == "faceVertexCounts") {
                    if (!readIntArray(meshData.faceVertexCounts)) {
                        error = "Failed parsing Mesh faceVertexCounts on " + primPath;
                        return false;
                    }
                }
                else if (attrName == "faceVertexIndices") {
                    if (!readIntArray(meshData.faceVertexIndices)) {
                        error = "Failed parsing Mesh faceVertexIndices on " + primPath;
                        return false;
                    }
                }
                else {
                    skipAttributeValue();
                }
                skipWhitespaceAndComments();
                if (peek() == '(') {
                    skipBalanced('(', ')');
                }
            }
            else {
                skipAttributeValue();
            }
        }

        float4x4 worldMat = parentWorld;
        if (hasTranslate || hasScale) {
            float4x4 tMat = float4x4::Identity();
            tMat.SetupByTranslation(translateVec);
            float4x4 sMat = float4x4::Identity();
            sMat.SetupByScale(scaleVec);
            worldMat = parentWorld * (tMat * sMat);
        }

        if (primType == "BasisCurves" && !curvesBatch.curveVertexCounts.empty()) {
            curvesBatch.worldTransform = worldMat;
            stage.curves.push_back(std::move(curvesBatch));
        }
        else if (primType == "Mesh" && !meshData.points.empty() && !meshData.faceVertexCounts.empty()) {
            meshData.worldTransform = worldMat;
            stage.meshes.push_back(std::move(meshData));
        }
        return true;
    }

    std::string src_;
    size_t pos_ = 0u;
};

bool extractWithBuiltInUsdaParser(
    const std::filesystem::path& usdPath,
    RawUsdGroomStage& outStage,
    std::string& error)
{
    const std::string ext = toLowerAscii(usdPath.extension().string());
    if (ext == ".usdc" || ext == ".usdz") {
        error = "Binary USD (" + ext + ") requires building with METALLIC_ENABLE_OPENUSD=ON; "
                "export as ASCII .usda or enable OpenUSD";
        return false;
    }

    std::ifstream in(usdPath);
    if (!in.good()) {
        error = "Unable to open USD groom file: " + usdPath.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    if (text.size() >= 8u && text.compare(0, 8, "PXR-USDC") == 0) {
        error = "Binary Crate USD file requires building with METALLIC_ENABLE_OPENUSD=ON; "
                "export as ASCII .usda or enable OpenUSD";
        return false;
    }

    UsdaGroomParser parser(std::move(text));
    return parser.parse(outStage, error);
}
#endif

} // namespace

bool isUsdGroomPath(const std::filesystem::path& path)
{
    const std::string ext = toLowerAscii(path.extension().string());
    return ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz";
}

bool importUsdGroom(
    const std::filesystem::path& usdPath,
    const UsdGroomImportOptions& options,
    UsdGroomImportResult& outResult,
    std::string& error)
{
    if (!isUsdGroomPath(usdPath)) {
        error = "importUsdGroom: unsupported file extension: " + usdPath.string();
        return false;
    }
    if (options.defaultMaterials.empty() || options.defaultMaterials.size() > 64u) {
        error = "importUsdGroom: defaultMaterials must contain 1..64 URIs";
        return false;
    }
    if (!std::isfinite(options.defaultRadius) || options.defaultRadius <= 0.0f) {
        error = "importUsdGroom: defaultRadius must be positive and finite";
        return false;
    }

    RawUsdGroomStage rawStage;
    UsdGroomImportResult candidate;
#if defined(METALLIC_HAS_OPENUSD) && METALLIC_HAS_OPENUSD
    candidate.usedNativeOpenUsd = true;
    if (!extractWithOpenUsd(usdPath, rawStage, candidate.warning, error)) {
        return false;
    }
#else
    candidate.usedNativeOpenUsd = false;
    if (!extractWithBuiltInUsdaParser(usdPath, rawStage, error)) {
        return false;
    }
#endif

    if (rawStage.curves.empty()) {
        error = "importUsdGroom: no UsdGeomBasisCurves prims found in " + usdPath.string();
        return false;
    }

    const float4x4 stageConv = stageConversionMatrix(rawStage.upAxis, rawStage.metersPerUnit);
    StrandAsset& asset = candidate.asset;
    asset.materialRoot = options.materialRoot;
    asset.materials = options.defaultMaterials;
    asset.binaryVersion = kStrandBinaryVersionV2;

    uint32_t nextStrandId = 0u;
    uint32_t nextGuideId = 0u;

    for (const RawUsdBasisCurves& batch : rawStage.curves) {
        const float4x4 combined = stageConv * batch.worldTransform;
        const float radiusScale = computeUniformScale(combined);
        size_t ptOffset = 0u;

        for (size_t cIdx = 0u; cIdx < batch.curveVertexCounts.size(); ++cIdx) {
            const int32_t rawCount = batch.curveVertexCounts[cIdx];
            if (rawCount < 2) {
                ptOffset += size_t(std::max(rawCount, 0));
                continue;
            }
            const size_t ptCount = size_t(rawCount);
            if (ptOffset + ptCount > batch.points.size()) {
                error = "importUsdGroom: curveVertexCounts exceed points array on " + batch.primPath;
                return false;
            }

            std::vector<StrandPoint> evalPoints;
            evaluateSingleCurve(batch, cIdx, ptOffset, ptCount, combined, radiusScale, options, evalPoints);
            if (evalPoints.size() < 2u) {
                ptOffset += ptCount;
                continue;
            }

            // Derive normal from authored normals (if provided) or fallback orthogonal to root tangent.
            float3 normalVec(0.0f, 0.0f, 1.0f);
            if (!batch.normals.empty()) {
                const size_t nIdx = (batch.normals.size() == batch.points.size())
                    ? ptOffset
                    : std::min(cIdx, batch.normals.size() - 1u);
                normalVec = transformNormal3(combined, batch.normals[nIdx]);
            }
            else {
                const float3 p0(evalPoints[0].position[0], evalPoints[0].position[1], evalPoints[0].position[2]);
                const float3 p1(evalPoints[1].position[0], evalPoints[1].position[1], evalPoints[1].position[2]);
                const float3 t = p1 - p0;
                const float3 ref = std::abs(t.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
                const float3 nRaw = cross(t, ref);
                const float len2 = dot(nRaw, nRaw);
                if (len2 > 1e-12f) {
                    normalVec = nRaw * (1.0f / std::sqrt(len2));
                }
            }

            if (batch.isGuide) {
                const uint32_t gSegs = uint32_t(evalPoints.size() - 1u);
                if (asset.guideSegmentCount + gSegs > kMaxStrandSegments) {
                    error = "importUsdGroom: guide segment budget exceeded";
                    return false;
                }
                StrandGuide guide;
                guide.id = nextGuideId++;
                guide.rootNormal = {normalVec.x, normalVec.y, normalVec.z};
                guide.points = std::move(evalPoints);
                asset.guideSegmentCount += gSegs;
                asset.guides.push_back(std::move(guide));
                ++candidate.importedGuideCount;
            }
            else {
                const uint32_t rSegs = uint32_t(evalPoints.size() - 1u);
                if (asset.segmentCount + rSegs > kMaxStrandSegments) {
                    error = "importUsdGroom: render segment budget exceeded (kMaxStrandSegments)";
                    return false;
                }
                NativeStrand strand;
                strand.id = nextStrandId++;
                uint32_t matIdx = 0u;
                if (!batch.groupIds.empty()) {
                    const int32_t grp = batch.groupIds[std::min(cIdx, batch.groupIds.size() - 1u)];
                    if (grp >= 0 && static_cast<size_t>(grp) < asset.materials.size()) {
                        matIdx = static_cast<uint32_t>(grp);
                    }
                }
                strand.material = matIdx;
                float op = options.defaultOpacity;
                if (!batch.opacities.empty()) {
                    const float rawOp = batch.opacities[std::min(cIdx, batch.opacities.size() - 1u)];
                    if (std::isfinite(rawOp)) {
                        op = std::clamp(rawOp, 0.0f, 1.0f);
                    }
                }
                strand.opacity = op;
                strand.normal = {normalVec.x, normalVec.y, normalVec.z};
                strand.points = std::move(evalPoints);
                asset.segmentCount += rSegs;
                asset.strands.push_back(std::move(strand));
                ++candidate.importedCurveCount;
            }

            ptOffset += ptCount;
        }
    }

    // If stage only contained curves marked as guides (no separate render curves), promote them to render curves too.
    if (asset.strands.empty() && !asset.guides.empty()) {
        for (const StrandGuide& g : asset.guides) {
            NativeStrand s;
            s.id = nextStrandId++;
            s.material = 0u;
            s.opacity = options.defaultOpacity;
            s.normal = g.rootNormal;
            s.points = g.points;
            asset.segmentCount += uint32_t(s.points.size() - 1u);
            asset.strands.push_back(std::move(s));
            ++candidate.importedCurveCount;
        }
    }

    if (asset.strands.empty()) {
        error = "importUsdGroom: no valid non-degenerate curves imported from " + usdPath.string();
        return false;
    }

    // Build 3-nearest guide bindings (using authored USD guides if present, or auto-generating when requested).
    if (!asset.guides.empty() || options.generateGuidesIfMissing) {
        GroomGuideBuildOptions guideOpts;
        guideOpts.guideRatio = options.autoGuideRatio;
        if (!buildGroomGuides(asset, guideOpts, error)) {
            return false;
        }
        candidate.importedGuideCount = uint32_t(asset.guides.size());
    }

    // Bind to scalp UsdGeomMesh if present and requested.
    if (options.bindToScalpMesh && !rawStage.meshes.empty()) {
        const RawUsdMesh* selectedMesh = nullptr;
        if (!options.scalpMeshPrimPath.empty()) {
            for (const RawUsdMesh& m : rawStage.meshes) {
                if (m.primPath == options.scalpMeshPrimPath) {
                    selectedMesh = &m;
                    break;
                }
            }
        }
        else {
            selectedMesh = &rawStage.meshes.front();
        }

        if (selectedMesh != nullptr) {
            std::vector<uint32_t> triIndices;
            size_t idxOffset = 0u;
            for (int32_t faceCount : selectedMesh->faceVertexCounts) {
                if (faceCount < 3 || idxOffset + size_t(faceCount) > selectedMesh->faceVertexIndices.size()) {
                    idxOffset += size_t(std::max(faceCount, 0));
                    continue;
                }
                const int32_t i0 = selectedMesh->faceVertexIndices[idxOffset];
                for (int32_t k = 1; k + 1 < faceCount; ++k) {
                    const int32_t i1 = selectedMesh->faceVertexIndices[idxOffset + size_t(k)];
                    const int32_t i2 = selectedMesh->faceVertexIndices[idxOffset + size_t(k + 1)];
                    if (i0 >= 0 && i1 >= 0 && i2 >= 0) {
                        triIndices.push_back(uint32_t(i0));
                        triIndices.push_back(uint32_t(i1));
                        triIndices.push_back(uint32_t(i2));
                    }
                }
                idxOffset += size_t(faceCount);
            }
            if (triIndices.size() >= 3u) {
                ScalpMeshView scalpView;
                scalpView.positions = selectedMesh->points;
                scalpView.indices = triIndices;
                scalpView.transform = stageConv * selectedMesh->worldTransform;
                if (!bindGroomToScalpMesh(asset, scalpView, error)) {
                    return false;
                }
                candidate.importedScalpTriangles = uint32_t(triIndices.size() / 3u);
            }
        }
    }

    outResult = std::move(candidate);
    error.clear();
    return true;
}

} // namespace metallic::scene
