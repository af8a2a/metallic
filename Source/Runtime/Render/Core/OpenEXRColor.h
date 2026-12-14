#pragma once

#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Environment/OpenEXRDecode.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>

namespace metallic::render::color {

struct EXRChromaticities {
    float redX = 0.64f;
    float redY = 0.33f;
    float greenX = 0.30f;
    float greenY = 0.60f;
    float blueX = 0.15f;
    float blueY = 0.06f;
    float whiteX = 0.3127f;
    float whiteY = 0.3290f;

    bool operator==(const EXRChromaticities&) const = default;
};

// Standard CIE 1931 xy chromaticities (SMPTE RP 177 / ITU-R / ACES S-2014-004).
inline constexpr EXRChromaticities kRec709Chromaticities{
    0.64f, 0.33f, 0.30f, 0.60f, 0.15f, 0.06f, 0.3127f, 0.3290f
};
inline constexpr EXRChromaticities kDisplayP3Chromaticities{
    0.680f, 0.320f, 0.265f, 0.690f, 0.150f, 0.060f, 0.3127f, 0.3290f
};
inline constexpr EXRChromaticities kRec2020Chromaticities{
    0.708f, 0.292f, 0.170f, 0.797f, 0.131f, 0.046f, 0.3127f, 0.3290f
};
inline constexpr EXRChromaticities kACEScgChromaticities{
    0.713f, 0.293f, 0.165f, 0.830f, 0.128f, 0.044f, 0.32168f, 0.33767f
};
inline constexpr EXRChromaticities kACESAP0Chromaticities{
    0.7347f, 0.2653f, 0.0000f, 1.0000f, 0.0001f, -0.0770f, 0.32168f, 0.33767f
};

inline constexpr Matrix kIdentityMatrix{
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0
};

inline constexpr EXRChromaticities fromCChromaticities(const MetallicEXRChromaticities& c)
{
    return {c.redX, c.redY, c.greenX, c.greenY, c.blueX, c.blueY, c.whiteX, c.whiteY};
}

inline constexpr std::array<float, 8> toChromaticitiesArray(const EXRChromaticities& c)
{
    return {c.redX, c.redY, c.greenX, c.greenY, c.blueX, c.blueY, c.whiteX, c.whiteY};
}

inline constexpr EXRChromaticities fromChromaticitiesArray(const std::array<float, 8>& values)
{
    return {values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]};
}

inline Matrix multiplyMatrices(const Matrix& a, const Matrix& b)
{
    Matrix out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r * 3 + c] =
                a[r * 3 + 0] * b[0 * 3 + c] +
                a[r * 3 + 1] * b[1 * 3 + c] +
                a[r * 3 + 2] * b[2 * 3 + c];
        }
    }
    return out;
}

inline bool invertMatrix(const Matrix& m, Matrix& out)
{
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = -(m[3] * m[8] - m[5] * m[6]);
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!std::isfinite(det) || std::abs(det) <= 1e-12) {
        return false;
    }
    const double invDet = 1.0 / det;
    out[0] = c00 * invDet;
    out[1] = -(m[1] * m[8] - m[2] * m[7]) * invDet;
    out[2] = (m[1] * m[5] - m[2] * m[4]) * invDet;
    out[3] = c01 * invDet;
    out[4] = (m[0] * m[8] - m[2] * m[6]) * invDet;
    out[5] = -(m[0] * m[5] - m[2] * m[3]) * invDet;
    out[6] = c02 * invDet;
    out[7] = -(m[0] * m[7] - m[1] * m[6]) * invDet;
    out[8] = (m[0] * m[4] - m[1] * m[3]) * invDet;
    return true;
}

inline bool chromaticitiesNear(const EXRChromaticities& a, const EXRChromaticities& b, float tolerance = 1e-4f)
{
    const auto lhs = toChromaticitiesArray(a);
    const auto rhs = toChromaticitiesArray(b);
    for (size_t i = 0; i < 8; ++i) {
        if (!std::isfinite(lhs[i]) || !std::isfinite(rhs[i]) || std::abs(lhs[i] - rhs[i]) > tolerance) {
            return false;
        }
    }
    return true;
}

inline bool computeRGBToXYZMatrix(const EXRChromaticities& c, Matrix& outRgbToXyz, std::string* error = nullptr)
{
    const auto setErr = [&](const char* msg) {
        if (error != nullptr) { *error = msg; }
    };
    const auto coords = toChromaticitiesArray(c);
    for (float v : coords) {
        if (!std::isfinite(v) || std::abs(double(v)) > 2.0) {
            setErr("EXR chromaticities contain non-finite or out-of-range coordinates");
            return false;
        }
    }

    const double wx = c.whiteX;
    const double wy = c.whiteY;
    const double wz = 1.0 - wx - wy;
    if (wx <= 1e-6 || wy <= 1e-6 || wz <= 1e-6) {
        setErr("EXR chromaticities white point must lie inside the positive CIE XYZ octant");
        return false;
    }

    const double rx = c.redX, ry = c.redY, rz = 1.0 - rx - ry;
    const double gx = c.greenX, gy = c.greenY, gz = 1.0 - gx - gy;
    const double bx = c.blueX, by = c.blueY, bz = 1.0 - bx - by;

    const Matrix primaries{
        rx, gx, bx,
        ry, gy, by,
        rz, gz, bz
    };
    const double det =
        rx * (gy * bz - gz * by) -
        gx * (ry * bz - rz * by) +
        bx * (ry * gz - rz * gy);
    if (!std::isfinite(det) || std::abs(det) <= 1e-7) {
        setErr("EXR chromaticities primaries are collinear or degenerate");
        return false;
    }

    Matrix invPrimaries{};
    if (!invertMatrix(primaries, invPrimaries)) {
        setErr("EXR chromaticities primary matrix is singular");
        return false;
    }

    const double Xw = wx / wy;
    const double Yw = 1.0;
    const double Zw = wz / wy;
    const double sr = invPrimaries[0] * Xw + invPrimaries[1] * Yw + invPrimaries[2] * Zw;
    const double sg = invPrimaries[3] * Xw + invPrimaries[4] * Yw + invPrimaries[5] * Zw;
    const double sb = invPrimaries[6] * Xw + invPrimaries[7] * Yw + invPrimaries[8] * Zw;
    if (!std::isfinite(sr) || !std::isfinite(sg) || !std::isfinite(sb) ||
        sr <= 1e-6 || sg <= 1e-6 || sb <= 1e-6) {
        setErr("EXR chromaticities white point yields non-positive primary luminance weights");
        return false;
    }

    outRgbToXyz = {
        rx * sr, gx * sg, bx * sb,
        ry * sr, gy * sg, by * sb,
        rz * sr, gz * sg, bz * sb
    };
    return true;
}

inline bool validateChromaticities(const EXRChromaticities& c, std::string* error = nullptr)
{
    Matrix unused{};
    return computeRGBToXYZMatrix(c, unused, error);
}

inline bool computeBradfordAdaptationMatrix(
    std::array<double, 2> srcWhiteXy,
    std::array<double, 2> dstWhiteXy,
    Matrix& outAdapt,
    std::string* error = nullptr)
{
    const auto setErr = [&](const char* msg) {
        if (error != nullptr) { *error = msg; }
    };
    if (!std::isfinite(srcWhiteXy[0]) || !std::isfinite(srcWhiteXy[1]) ||
        !std::isfinite(dstWhiteXy[0]) || !std::isfinite(dstWhiteXy[1]) ||
        srcWhiteXy[0] <= 1e-6 || srcWhiteXy[1] <= 1e-6 || 1.0 - srcWhiteXy[0] - srcWhiteXy[1] <= 1e-6 ||
        dstWhiteXy[0] <= 1e-6 || dstWhiteXy[1] <= 1e-6 || 1.0 - dstWhiteXy[0] - dstWhiteXy[1] <= 1e-6) {
        setErr("Invalid white point for Bradford chromatic adaptation");
        return false;
    }
    if (std::abs(srcWhiteXy[0] - dstWhiteXy[0]) <= 1e-6 &&
        std::abs(srcWhiteXy[1] - dstWhiteXy[1]) <= 1e-6) {
        outAdapt = kIdentityMatrix;
        return true;
    }

    static constexpr Matrix kBradford{
         0.8951,  0.2664, -0.1614,
        -0.7502,  1.7135,  0.0367,
         0.0389, -0.0685,  1.0296
    };
    Matrix invBradford{};
    if (!invertMatrix(kBradford, invBradford)) {
        setErr("Failed to invert Bradford matrix");
        return false;
    }

    const std::array<double, 3> ws{
        srcWhiteXy[0] / srcWhiteXy[1], 1.0, (1.0 - srcWhiteXy[0] - srcWhiteXy[1]) / srcWhiteXy[1]
    };
    const std::array<double, 3> wt{
        dstWhiteXy[0] / dstWhiteXy[1], 1.0, (1.0 - dstWhiteXy[0] - dstWhiteXy[1]) / dstWhiteXy[1]
    };
    std::array<double, 3> coneSrc{};
    std::array<double, 3> coneDst{};
    for (int r = 0; r < 3; ++r) {
        coneSrc[r] = kBradford[r * 3 + 0] * ws[0] + kBradford[r * 3 + 1] * ws[1] + kBradford[r * 3 + 2] * ws[2];
        coneDst[r] = kBradford[r * 3 + 0] * wt[0] + kBradford[r * 3 + 1] * wt[1] + kBradford[r * 3 + 2] * wt[2];
        if (!std::isfinite(coneSrc[r]) || !std::isfinite(coneDst[r]) || coneSrc[r] <= 1e-6 || coneDst[r] <= 1e-6) {
            setErr("Non-physical white point produced non-positive Bradford cone response");
            return false;
        }
    }

    const Matrix scale{
        coneDst[0] / coneSrc[0], 0.0, 0.0,
        0.0, coneDst[1] / coneSrc[1], 0.0,
        0.0, 0.0, coneDst[2] / coneSrc[2]
    };
    outAdapt = multiplyMatrices(invBradford, multiplyMatrices(scale, kBradford));
    return true;
}

inline EXRChromaticities chromaticitiesForColorSpace(ColorSpaceDesc space)
{
    switch (space.primaries) {
        case ColorPrimaries::ACESAP1: return kACEScgChromaticities;
        case ColorPrimaries::ACESAP0: return kACESAP0Chromaticities;
        case ColorPrimaries::Rec2020: return kRec2020Chromaticities;
        case ColorPrimaries::Rec709:
        default:
            return kRec709Chromaticities;
    }
}

inline std::optional<ColorSpaceDesc> matchKnownLinearColorSpace(
    const EXRChromaticities& c,
    float tolerance = 1e-4f)
{
    if (chromaticitiesNear(c, kACEScgChromaticities, tolerance)) {
        return kACEScg;
    }
    if (chromaticitiesNear(c, kRec709Chromaticities, tolerance)) {
        return kLinearRec709;
    }
    if (chromaticitiesNear(c, kACESAP0Chromaticities, tolerance)) {
        return ColorSpaceDesc{ColorPrimaries::ACESAP0, WhitePoint::ACESD60, TransferFunction::Linear};
    }
    if (chromaticitiesNear(c, kRec2020Chromaticities, tolerance)) {
        return ColorSpaceDesc{ColorPrimaries::Rec2020, WhitePoint::D65, TransferFunction::Linear};
    }
    return std::nullopt;
}

inline bool computeChromaticitiesToWorkingMatrix(
    const EXRChromaticities& src,
    SceneWorkingColorSpace target,
    Matrix& outMatrix,
    std::string* error = nullptr)
{
    Matrix srcToXyz{};
    if (!computeRGBToXYZMatrix(src, srcToXyz, error)) {
        return false;
    }

    const EXRChromaticities targetChroma =
        target == SceneWorkingColorSpace::ACEScg ? kACEScgChromaticities : kRec709Chromaticities;
    if (chromaticitiesNear(src, targetChroma, 1e-5f)) {
        outMatrix = kIdentityMatrix;
        return true;
    }

    Matrix adapt{};
    if (!computeBradfordAdaptationMatrix(
            {double(src.whiteX), double(src.whiteY)},
            {double(targetChroma.whiteX), double(targetChroma.whiteY)},
            adapt,
            error)) {
        return false;
    }

    const Matrix& xyzToTarget = target == SceneWorkingColorSpace::ACEScg ? kXYZToAP1 : kXYZToRec709;
    outMatrix = multiplyMatrices(xyzToTarget, multiplyMatrices(adapt, srcToXyz));
    return true;
}

inline bool parseEXRHeaderColorSpace(std::string_view rawName, EXRChromaticities& outChromaticities)
{
    std::string key;
    key.reserve(rawName.size());
    for (char ch : rawName) {
        if (std::isalnum(static_cast<unsigned char>(ch))) {
            key.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    if (key.empty()) {
        return false;
    }
    if (key == "acescg" || key == "linap1" || key == "linap1scene" || key == "acesacescg" || key == "linearap1") {
        outChromaticities = kACEScgChromaticities;
        return true;
    }
    if (key == "linap0" || key == "aces20651" || key == "acesaces20651" || key == "ap0" || key == "linearap0") {
        outChromaticities = kACESAP0Chromaticities;
        return true;
    }
    if (key == "linrec709" || key == "linsrgb" || key == "linearrec709" || key == "linearsrgb" ||
        key == "linearrec709srgb" || key == "utilitylinearsrgb" || key == "rec709" || key == "srgblinear") {
        outChromaticities = kRec709Chromaticities;
        return true;
    }
    if (key == "linrec2020" || key == "linearrec2020" || key == "rec2020" || key == "bt2020" || key == "linearbt2020") {
        outChromaticities = kRec2020Chromaticities;
        return true;
    }
    if (key == "linp3d65" || key == "linearp3d65" || key == "displayp3" || key == "lineardisplayp3" ||
        key == "p3d65" || key == "dcip3d65") {
        outChromaticities = kDisplayP3Chromaticities;
        return true;
    }
    return false;
}

// Precedence: explicit caller override > EXR chromaticities > EXR header colorSpace string >
// SMPTE ST 2065-4 acesImageContainerFlag==1 (AP0) > OpenEXR spec default (linear Rec.709/D65).
inline bool resolveEXRChromaticities(
    const MetallicEXRMetadata& meta,
    std::optional<ColorSpaceDesc> explicitOverride,
    EXRChromaticities& outChromaticities,
    std::string* error = nullptr)
{
    if (explicitOverride.has_value()) {
        if (explicitOverride->transfer != TransferFunction::Linear) {
            if (error != nullptr) { *error = "OpenEXR images are linear float/half; non-linear override transfer is unsupported"; }
            return false;
        }
        outChromaticities = chromaticitiesForColorSpace(*explicitOverride);
        return true;
    }
    if (meta.hasChromaticities) {
        const EXRChromaticities chroma = fromCChromaticities(meta.chromaticities);
        if (!validateChromaticities(chroma, error)) {
            return false;
        }
        outChromaticities = chroma;
        return true;
    }
    if (meta.hasColorSpaceName) {
        if (parseEXRHeaderColorSpace(meta.colorSpaceName, outChromaticities)) {
            return true;
        }
        if (error != nullptr) {
            *error = std::string("Unsupported OpenEXR header color space '") + meta.colorSpaceName +
                "' without chromaticities attribute";
        }
        return false;
    }
    if (meta.hasAcesImageContainerFlag && meta.acesImageContainerFlag == 1) {
        outChromaticities = kACESAP0Chromaticities;
        return true;
    }
    outChromaticities = kRec709Chromaticities;
    return true;
}

inline bool resolveEXRToWorkingMatrix(
    const MetallicEXRMetadata& meta,
    std::optional<ColorSpaceDesc> explicitOverride,
    SceneWorkingColorSpace workingSpace,
    Matrix& outMatrix,
    std::string* error = nullptr)
{
    EXRChromaticities src{};
    if (!resolveEXRChromaticities(meta, explicitOverride, src, error)) {
        return false;
    }
    return computeChromaticitiesToWorkingMatrix(src, workingSpace, outMatrix, error);
}

} // namespace metallic::render::color
