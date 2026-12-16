#pragma once

#include "Runtime/Environment/Atmosphere.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <string_view>

namespace metallic::environment {

enum class CelestialIrradianceMode : uint8_t {
    // Advanced: physical atmosphere directly consumes topOfAtmosphereIrradiance
    // (680, 550, 440 nm in W/m^2/nm). Default for legacy scenes and C++ structs.
    Spectral = 0,
    // Standard: physical atmosphere derives TOA spectral irradiance from
    // Linear Rec.709 color and incident illuminance (lux).
    Photometric = 1,
};

inline constexpr float kMaxCelestialTOAIrradiance = 100.0f;
inline constexpr float kDefaultSunAngularRadiusRadians = 0.00465f;
inline constexpr float kDefaultMoonAngularRadiusRadians = 0.0045f;
inline const float3 kDefaultSunTOAIrradiance{1.474f, 1.8504f, 1.91198f};
inline const float3 kDefaultMoonTOAIrradiance{2.948e-6f, 3.7008e-6f, 3.82396e-6f};

inline const char* celestialIrradianceModeName(CelestialIrradianceMode mode)
{
    switch (mode) {
    case CelestialIrradianceMode::Spectral: return "spectral";
    case CelestialIrradianceMode::Photometric: return "photometric";
    }
    return "invalid";
}

inline bool parseCelestialIrradianceMode(std::string_view name, CelestialIrradianceMode& outMode)
{
    if (name == "spectral") {
        outMode = CelestialIrradianceMode::Spectral;
        return true;
    }
    if (name == "photometric") {
        outMode = CelestialIrradianceMode::Photometric;
        return true;
    }
    return false;
}

inline bool validCelestialIrradianceMode(CelestialIrradianceMode mode)
{
    return mode == CelestialIrradianceMode::Spectral || mode == CelestialIrradianceMode::Photometric;
}

struct CelestialPhotometricValues {
    // Linear Rec.709 RGB tint multiplier (normalized to max channel <= 1 when derived from a spectrum).
    float3 color{1.0f, 1.0f, 1.0f};
    // Incident illuminance scale in lux perpendicular to emitted direction.
    float illuminance = 0.0f;
};

namespace detail {

// 1 nm trapezoidal quadrature over 360..830 nm of piecewise-linear basis
// functions at 680, 550, 440 nm against Wyman/Sloan/Shirley 2013 analytic
// CIE 1931 CMFs, multiplied by 683 lm/W. Must match Atmosphere.slang::spectralToWorking
// and AtmosphereResources.cpp::atmosphereSpectrumToWorking.
inline constexpr double kSpectralToXYZ[9]{
    683.0 * 32.2813132251, 683.0 * 57.6281726163, 683.0 * 16.8049788713,
    683.0 * 18.3286150698, 683.0 * 76.9932864076, 683.0 * 11.6242660516,
    683.0 * 0.00697408432, 683.0 * 17.1338590149, 683.0 * 89.7146153395,
};

// Matches Runtime/Render/Core/ColorSpaceMatrices.h.
inline constexpr double kXYZToLinearRec709[9]{
     3.2409699419, -1.5373831776, -0.4986107603,
    -0.9692436363,  1.8759675015,  0.0415550574,
     0.0556300797, -0.2039769589,  1.0569715142,
};

inline constexpr double kLinearRec709ToXYZ[9]{
    0.4123907993, 0.3575843394, 0.1804807884,
    0.2126390059, 0.7151686788, 0.0721923154,
    0.0193308187, 0.1191947798, 0.9505321522,
};

inline constexpr std::array<double, 9> multiply3x3(const double (&a)[9], const double (&b)[9])
{
    std::array<double, 9> out{};
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                a[r * 3 + 1] * b[1 * 3 + c] + a[r * 3 + 2] * b[2 * 3 + c];
        }
    }
    return out;
}

inline constexpr std::array<double, 9> kSpectralToLinearRec709 = multiply3x3(kXYZToLinearRec709, kSpectralToXYZ);

inline std::array<double, 3> matVec3(const std::array<double, 9>& m, const std::array<double, 3>& v)
{
    return {
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    };
}

inline std::array<double, 3> matVec3(const double (&m)[9], const std::array<double, 3>& v)
{
    return {
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    };
}

inline bool solve3x3(const std::array<double, 9>& a, const std::array<double, 3>& b, std::array<double, 3>& x)
{
    const double c00 = a[4] * a[8] - a[5] * a[7];
    const double c01 = a[5] * a[6] - a[3] * a[8];
    const double c02 = a[3] * a[7] - a[4] * a[6];
    const double det = a[0] * c00 + a[1] * c01 + a[2] * c02;
    if (!std::isfinite(det) || std::abs(det) < 1e-30) { return false; }
    const double invDet = 1.0 / det;
    const double c10 = a[2] * a[7] - a[1] * a[8];
    const double c11 = a[0] * a[8] - a[2] * a[6];
    const double c12 = a[1] * a[6] - a[0] * a[7];
    const double c20 = a[1] * a[5] - a[2] * a[4];
    const double c21 = a[2] * a[3] - a[0] * a[5];
    const double c22 = a[0] * a[4] - a[1] * a[3];
    x[0] = (c00 * b[0] + c10 * b[1] + c20 * b[2]) * invDet;
    x[1] = (c01 * b[0] + c11 * b[1] + c21 * b[2]) * invDet;
    x[2] = (c02 * b[0] + c12 * b[1] + c22 * b[2]) * invDet;
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

} // namespace detail

inline float3 celestialSpectrumToXYZ(float3 spectrum)
{
    const auto xyz = detail::matVec3(detail::kSpectralToXYZ, {spectrum.x, spectrum.y, spectrum.z});
    return float3(static_cast<float>(xyz[0]), static_cast<float>(xyz[1]), static_cast<float>(xyz[2]));
}

// Photometric CIE Y illuminance (lux) of a 680/550/440 nm spectral irradiance (W/m^2/nm).
inline float celestialSpectrumIlluminance(float3 spectrum)
{
    return static_cast<float>(
        detail::kSpectralToXYZ[3] * double(spectrum.x) +
        detail::kSpectralToXYZ[4] * double(spectrum.y) +
        detail::kSpectralToXYZ[5] * double(spectrum.z));
}

inline float3 celestialSpectrumToLinearRec709(float3 spectrum)
{
    const auto rgb = detail::matVec3(detail::kSpectralToLinearRec709, {spectrum.x, spectrum.y, spectrum.z});
    return float3(static_cast<float>(rgb[0]), static_cast<float>(rgb[1]), static_cast<float>(rgb[2]));
}

// Decomposes a 680/550/440 nm TOA spectrum into Linear Rec.709 tint (max channel = 1)
// and incident illuminance scale (lux) such that color * illuminance reproduces the
// Linear Rec.709 irradiance directly.
inline CelestialPhotometricValues celestialSpectrumToPhotometric(float3 spectrum)
{
    const auto rgb = detail::matVec3(detail::kSpectralToLinearRec709, {spectrum.x, spectrum.y, spectrum.z});
    const double r = std::max(rgb[0], 0.0);
    const double g = std::max(rgb[1], 0.0);
    const double b = std::max(rgb[2], 0.0);
    const double peak = std::max({r, g, b});
    if (!std::isfinite(peak) || peak <= 0.0) {
        return {float3(1.0f, 1.0f, 1.0f), 0.0f};
    }
    return {
        float3(static_cast<float>(r / peak), static_cast<float>(g / peak), static_cast<float>(b / peak)),
        static_cast<float>(peak),
    };
}

// Converts Linear Rec.709 color multiplier + incident illuminance (lux) to the
// closest non-negative 680/550/440 nm TOA spectral irradiance (W/m^2/nm).
// Exact to machine precision for all colors inside the 3-band spectral cone
// (including all Planckian blackbody colors 1800K..20000K and natural daylight).
inline float3 celestialPhotometricToSpectrum(float3 linearRec709Color, float illuminanceLux)
{
    if (!std::isfinite(illuminanceLux) || illuminanceLux <= 0.0f ||
        !std::isfinite(linearRec709Color.x) || !std::isfinite(linearRec709Color.y) ||
        !std::isfinite(linearRec709Color.z)) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    const std::array<double, 3> target{
        std::max(double(linearRec709Color.x), 0.0) * double(illuminanceLux),
        std::max(double(linearRec709Color.y), 0.0) * double(illuminanceLux),
        std::max(double(linearRec709Color.z), 0.0) * double(illuminanceLux),
    };
    if (target[0] <= 0.0 && target[1] <= 0.0 && target[2] <= 0.0) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    const auto& A = detail::kSpectralToLinearRec709;
    std::array<double, 3> exact{};
    if (detail::solve3x3(A, target, exact) && exact[0] >= 0.0 && exact[1] >= 0.0 && exact[2] >= 0.0) {
        return float3(static_cast<float>(exact[0]), static_cast<float>(exact[1]), static_cast<float>(exact[2]));
    }

    // Active-set exact 3x3 NNLS over all 6 non-empty proper subsets of {0, 1, 2}.
    const auto colDot = [&](size_t c0, size_t c1) {
        return A[0 * 3 + c0] * A[0 * 3 + c1] + A[1 * 3 + c0] * A[1 * 3 + c1] + A[2 * 3 + c0] * A[2 * 3 + c1];
    };
    const auto colRhs = [&](size_t c) {
        return A[0 * 3 + c] * target[0] + A[1 * 3 + c] * target[1] + A[2 * 3 + c] * target[2];
    };
    const auto residualSq = [&](const std::array<double, 3>& s) {
        const auto pred = detail::matVec3(A, s);
        const double d0 = pred[0] - target[0];
        const double d1 = pred[1] - target[1];
        const double d2 = pred[2] - target[2];
        return d0 * d0 + d1 * d1 + d2 * d2;
    };

    std::array<double, 3> best{0.0, 0.0, 0.0};
    double bestError = target[0] * target[0] + target[1] * target[1] + target[2] * target[2];

    for (size_t i = 0; i < 3; ++i) {
        const double denom = colDot(i, i);
        if (denom <= 0.0) { continue; }
        const double val = colRhs(i) / denom;
        if (val < 0.0 || !std::isfinite(val)) { continue; }
        std::array<double, 3> cand{0.0, 0.0, 0.0};
        cand[i] = val;
        const double err = residualSq(cand);
        if (err < bestError) {
            bestError = err;
            best = cand;
        }
    }

    constexpr std::array<std::pair<size_t, size_t>, 3> kPairs{{{0, 1}, {0, 2}, {1, 2}}};
    for (const auto& [i, j] : kPairs) {
        const double g00 = colDot(i, i);
        const double g01 = colDot(i, j);
        const double g11 = colDot(j, j);
        const double det = g00 * g11 - g01 * g01;
        if (std::abs(det) < 1e-30) { continue; }
        const double r0 = colRhs(i);
        const double r1 = colRhs(j);
        const double si = (g11 * r0 - g01 * r1) / det;
        const double sj = (g00 * r1 - g01 * r0) / det;
        if (si < 0.0 || sj < 0.0 || !std::isfinite(si) || !std::isfinite(sj)) { continue; }
        std::array<double, 3> cand{0.0, 0.0, 0.0};
        cand[i] = si;
        cand[j] = sj;
        const double err = residualSq(cand);
        if (err < bestError) {
            bestError = err;
            best = cand;
        }
    }

    return float3(static_cast<float>(best[0]), static_cast<float>(best[1]), static_cast<float>(best[2]));
}

// Maximum illuminance (lux) for a given Linear Rec.709 color whose derived TOA
// spectrum remains within kMaxCelestialTOAIrradiance (100 W/m^2/nm).
inline float maxPhysicalIlluminanceForColor(float3 linearRec709Color)
{
    const float3 unitSpectrum = celestialPhotometricToSpectrum(linearRec709Color, 1.0f);
    const float peak = std::max({unitSpectrum.x, unitSpectrum.y, unitSpectrum.z});
    if (!std::isfinite(peak) || peak <= 0.0f) { return 1e12f; }
    // Margin of 1e-4 avoids fp32 rounding crossing kMaxCelestialTOAIrradiance.
    return static_cast<float>((double(kMaxCelestialTOAIrradiance) * (1.0 - 1e-4)) / double(peak));
}

// Planckian blackbody chromaticity integrated against Wyman/Sloan/Shirley 2013
// CIE 1931 CMFs (10 nm trapezoidal quadrature over 360..830 nm), normalized to
// Linear Rec.709 max channel = 1.0.
inline float3 kelvinToLinearRec709(float kelvin)
{
    const double T = std::clamp(std::isfinite(kelvin) ? double(kelvin) : 6500.0, 1500.0, 25000.0);
    constexpr double kC2NmK = 1.438776877e7;
    constexpr double kRefWl = 550.0;
    const double refExp = kC2NmK / (kRefWl * T);
    double X = 0.0, Y = 0.0, Z = 0.0;
    constexpr int kSteps = 47; // 360..830 nm in 10 nm steps.
    for (int i = 0; i <= kSteps; ++i) {
        const double wl = 360.0 + 10.0 * i;
        const double w = (i == 0 || i == kSteps) ? 0.5 : 1.0;
        const double exponent = kC2NmK / (wl * T);
        const double ratio = kRefWl / wl;
        const double ratio5 = ratio * ratio * ratio * ratio * ratio;
        const double spd = ratio5 * std::exp(refExp - exponent) / (1.0 - std::exp(-exponent));

        const double tx1 = (wl - 442.0) * (wl < 442.0 ? 0.0624 : 0.0374);
        const double tx2 = (wl - 599.8) * (wl < 599.8 ? 0.0264 : 0.0323);
        const double tx3 = (wl - 501.1) * (wl < 501.1 ? 0.0490 : 0.0382);
        const double xbar = 0.362 * std::exp(-0.5 * tx1 * tx1) +
            1.056 * std::exp(-0.5 * tx2 * tx2) - 0.065 * std::exp(-0.5 * tx3 * tx3);

        const double ty1 = (wl - 568.8) * (wl < 568.8 ? 0.0213 : 0.0247);
        const double ty2 = (wl - 530.9) * (wl < 530.9 ? 0.0613 : 0.0322);
        const double ybar = 0.821 * std::exp(-0.5 * ty1 * ty1) + 0.286 * std::exp(-0.5 * ty2 * ty2);

        const double tz1 = (wl - 437.0) * (wl < 437.0 ? 0.0845 : 0.0278);
        const double tz2 = (wl - 459.0) * (wl < 459.0 ? 0.0385 : 0.0725);
        const double zbar = 1.217 * std::exp(-0.5 * tz1 * tz1) + 0.681 * std::exp(-0.5 * tz2 * tz2);

        X += w * spd * xbar;
        Y += w * spd * ybar;
        Z += w * spd * zbar;
    }
    const auto rgb = detail::matVec3(detail::kXYZToLinearRec709, {X, Y, Z});
    const double r = std::max(rgb[0], 0.0);
    const double g = std::max(rgb[1], 0.0);
    const double b = std::max(rgb[2], 0.0);
    const double peak = std::max({r, g, b});
    if (peak <= 0.0) { return float3(1.0f, 1.0f, 1.0f); }
    return float3(static_cast<float>(r / peak), static_cast<float>(g / peak), static_cast<float>(b / peak));
}

// Approximate correlated color temperature (McCamy's cubic) for UI readout.
inline float estimateCorrelatedColorTemperatureKelvin(float3 linearRec709Color)
{
    const auto xyz = detail::matVec3(detail::kLinearRec709ToXYZ,
        {std::max(double(linearRec709Color.x), 0.0),
         std::max(double(linearRec709Color.y), 0.0),
         std::max(double(linearRec709Color.z), 0.0)});
    const double sum = xyz[0] + xyz[1] + xyz[2];
    if (!std::isfinite(sum) || sum <= 1e-12) { return 6500.0f; }
    const double x = xyz[0] / sum;
    const double y = xyz[1] / sum;
    const double denom = 0.1858 - y;
    if (std::abs(denom) < 1e-6) { return 6500.0f; }
    const double n = (x - 0.3320) / denom;
    const double cct = ((449.0 * n + 3525.0) * n + 6823.3) * n + 5520.33;
    if (!std::isfinite(cct)) { return 6500.0f; }
    return static_cast<float>(std::clamp(cct, 1800.0, 20000.0));
}

// ENU world frame (X east, Y up, Z north): elevation is degrees above horizon,
// azimuth is degrees clockwise from north (0=N, 90=E, 180=S, 270=W).
// Returns emitted-light direction (pointing from source toward scene).
inline float3 celestialDirectionFromElevationAzimuth(float elevationDegrees, float azimuthDegrees)
{
    constexpr double kDegToRad = std::numbers::pi_v<double> / 180.0;
    const double el = std::clamp(double(elevationDegrees), -90.0, 90.0) * kDegToRad;
    const double az = double(azimuthDegrees) * kDegToRad;
    const double cosEl = std::cos(el);
    return float3(
        static_cast<float>(-std::sin(az) * cosEl),
        static_cast<float>(-std::sin(el)),
        static_cast<float>(-std::cos(az) * cosEl));
}

inline std::pair<float, float> celestialElevationAzimuthFromDirection(float3 emissionDirection)
{
    const double dx = -double(emissionDirection.x);
    const double dy = -double(emissionDirection.y);
    const double dz = -double(emissionDirection.z);
    const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!std::isfinite(len) || len < 1e-12) { return {90.0f, 0.0f}; }
    constexpr double kRadToDeg = 180.0 / std::numbers::pi_v<double>;
    const double el = std::asin(std::clamp(dy / len, -1.0, 1.0)) * kRadToDeg;
    double az = std::atan2(dx, dz) * kRadToDeg;
    if (az < 0.0) { az += 360.0; }
    return {static_cast<float>(el), static_cast<float>(az)};
}

// Sea-level spectral transmittance toward a celestial source using the same
// 64-step quadratic quadrature as Shaders/Modules/Atmosphere.slang::integrateTransmittance.
inline float3 estimateSeaLevelTransmittance(const AtmosphereState& atmosphere, float3 emissionDirection)
{
    const double dx = -double(emissionDirection.x);
    const double dy = -double(emissionDirection.y);
    const double dz = -double(emissionDirection.z);
    const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!std::isfinite(len) || len < 1e-12 || !validAtmosphereState(atmosphere)) { return float3(0.0f); }
    const double mu = dy / len;
    if (mu <= 0.0) { return float3(0.0f); }

    const double r0 = double(atmosphere.bottomRadiusKm);
    const double rTop = double(atmosphere.topRadiusKm);
    const double disc = std::max(r0 * r0 * (mu * mu - 1.0) + rTop * rTop, 0.0);
    const double pathEnd = std::max(-r0 * mu + std::sqrt(disc), 0.0);
    if (pathEnd <= 0.0) { return float3(1.0f); }

    double od0 = 0.0, od1 = 0.0, od2 = 0.0;
    const double rayH = std::max(double(atmosphere.rayleighScaleHeightKm), 0.001);
    const double mieH = std::max(double(atmosphere.mieScaleHeightKm), 0.001);
    const double ozCenter = double(atmosphere.ozoneCenterAltitudeKm);
    const double ozWidth = std::max(double(atmosphere.ozoneWidthKm), 0.001);
    for (uint32_t step = 0; step < 64; ++step) {
        const double u0 = double(step) / 64.0;
        const double u1 = double(step + 1u) / 64.0;
        const double t0 = pathEnd * u0 * u0;
        const double t1 = pathEnd * u1 * u1;
        const double tm = 0.5 * (t0 + t1);
        const double dt = t1 - t0;
        const double radius = std::sqrt(r0 * r0 + 2.0 * r0 * mu * tm + tm * tm);
        const double h = std::max(radius - r0, 0.0);
        const double dRay = std::exp(-h / rayH);
        const double dMie = std::exp(-h / mieH);
        const double dOz = std::clamp(1.0 - std::abs(h - ozCenter) / ozWidth, 0.0, 1.0);
        od0 += (double(atmosphere.rayleighScattering.x) * dRay +
            double(atmosphere.mieExtinction.x) * dMie + double(atmosphere.ozoneAbsorption.x) * dOz) * dt;
        od1 += (double(atmosphere.rayleighScattering.y) * dRay +
            double(atmosphere.mieExtinction.y) * dMie + double(atmosphere.ozoneAbsorption.y) * dOz) * dt;
        od2 += (double(atmosphere.rayleighScattering.z) * dRay +
            double(atmosphere.mieExtinction.z) * dMie + double(atmosphere.ozoneAbsorption.z) * dOz) * dt;
    }
    return float3(
        static_cast<float>(std::exp(-std::min(od0, 80.0))),
        static_cast<float>(std::exp(-std::min(od1, 80.0))),
        static_cast<float>(std::exp(-std::min(od2, 80.0))));
}

inline float estimateSeaLevelIlluminance(const AtmosphereState& atmosphere, float3 toaSpectrum, float3 emissionDirection)
{
    const float3 T = estimateSeaLevelTransmittance(atmosphere, emissionDirection);
    return celestialSpectrumIlluminance(float3(toaSpectrum.x * T.x, toaSpectrum.y * T.y, toaSpectrum.z * T.z));
}

struct CelestialLightPreset {
    const char* id = "";
    const char* label = "";
    const char* description = "";
    CelestialIrradianceMode irradianceMode = CelestialIrradianceMode::Photometric;
    // Linear Rec.709 color multiplier and TOA/incident illuminance (lux).
    float3 color{1.0f, 1.0f, 1.0f};
    float illuminance = 0.0f;
    // Used directly when irradianceMode == Spectral; otherwise derived from color & illuminance.
    float3 topOfAtmosphereIrradiance{0.0f, 0.0f, 0.0f};
    float angularRadius = kDefaultSunAngularRadiusRadians;
};

inline std::span<const CelestialLightPreset> sunLightPresets()
{
    static const std::array<CelestialLightPreset, 8> kPresets = [] {
        const auto earthPhotometric = celestialSpectrumToPhotometric(kDefaultSunTOAIrradiance);
        auto makePhotometric = [](const char* id, const char* label, const char* description,
            float3 color, float lux, float angularRadius) {
            return CelestialLightPreset{
                .id = id,
                .label = label,
                .description = description,
                .irradianceMode = CelestialIrradianceMode::Photometric,
                .color = color,
                .illuminance = lux,
                .topOfAtmosphereIrradiance = celestialPhotometricToSpectrum(color, lux),
                .angularRadius = angularRadius,
            };
        };
        return std::array<CelestialLightPreset, 8>{{
            CelestialLightPreset{
                .id = "earth-solar-constant",
                .label = "Earth Solar Constant (131 klux, Spectral TOA)",
                .description = "Physical Bruneton/Hillaire TOA solar spectrum (~131 klux TOA, ~111 klux sea-level noon).",
                .irradianceMode = CelestialIrradianceMode::Spectral,
                .color = earthPhotometric.color,
                .illuminance = earthPhotometric.illuminance,
                .topOfAtmosphereIrradiance = kDefaultSunTOAIrradiance,
                .angularRadius = kDefaultSunAngularRadiusRadians,
            },
            makePhotometric("clear-daylight",
                "Clear Daylight (120,000 lux, 5800K)",
                "Crisp outdoor physical daylight matching UE / Unity HDRP high-sun defaults.",
                kelvinToLinearRec709(5800.0f), 120000.0f, kDefaultSunAngularRadiusRadians),
            makePhotometric("neutral-noon",
                "Neutral Noon (100,000 lux, D65 White)",
                "Standard 100 klux neutral white reference for migrating mature PBR scenes.",
                float3(1.0f, 1.0f, 1.0f), 100000.0f, kDefaultSunAngularRadiusRadians),
            makePhotometric("warm-afternoon",
                "Warm Afternoon (85,000 lux, 5000K)",
                "Slightly warm afternoon daylight for outdoor architecture and foliage.",
                kelvinToLinearRec709(5000.0f), 85000.0f, kDefaultSunAngularRadiusRadians),
            makePhotometric("golden-hour",
                "Golden Hour (45,000 lux, 3500K)",
                "Warm low-angle golden sunlight tint for sunset / dusk lookdev scenes.",
                kelvinToLinearRec709(3500.0f), 45000.0f, 0.00524f),
            makePhotometric("overcast-daylight",
                "Overcast / Soft Sun (25,000 lux, 6500K)",
                "Diffused overcast daylight with wider 3 deg angular radius for soft shadows.",
                kelvinToLinearRec709(6500.0f), 25000.0f, 0.05236f),
            makePhotometric("studio-soft-sun",
                "Studio / LookDev Sun (10,000 lux, 5500K)",
                "Moderate 10 klux sun for lookdev scenes authored around EV 10-12.",
                kelvinToLinearRec709(5500.0f), 10000.0f, 0.00873f),
            makePhotometric("legacy-low-exposure",
                "Low-Exposure / Legacy (10 lux, D65 White)",
                "Non-physical EV0 directional intensity matching legacy UE/glTF scenes.",
                float3(1.0f, 1.0f, 1.0f), 10.0f, kDefaultSunAngularRadiusRadians),
        }};
    }();
    return kPresets;
}

inline std::span<const CelestialLightPreset> moonLightPresets()
{
    static const std::array<CelestialLightPreset, 4> kPresets = [] {
        const auto moonPhotometric = celestialSpectrumToPhotometric(kDefaultMoonTOAIrradiance);
        auto makePhotometric = [](const char* id, const char* label, const char* description,
            float3 color, float lux, float angularRadius) {
            return CelestialLightPreset{
                .id = id,
                .label = label,
                .description = description,
                .irradianceMode = CelestialIrradianceMode::Photometric,
                .color = color,
                .illuminance = lux,
                .topOfAtmosphereIrradiance = celestialPhotometricToSpectrum(color, lux),
                .angularRadius = angularRadius,
            };
        };
        return std::array<CelestialLightPreset, 4>{{
            CelestialLightPreset{
                .id = "physical-full-moon",
                .label = "Full Moon (0.26 lux, Spectral TOA)",
                .description = "Physical full-Moon TOA spectrum (~0.26 lux TOA).",
                .irradianceMode = CelestialIrradianceMode::Spectral,
                .color = moonPhotometric.color,
                .illuminance = moonPhotometric.illuminance,
                .topOfAtmosphereIrradiance = kDefaultMoonTOAIrradiance,
                .angularRadius = kDefaultMoonAngularRadiusRadians,
            },
            makePhotometric("full-moon-photometric",
                "Full Moon (0.27 lux, 4100K)",
                "Physically based warm lunar reflection (~4100K, 0.27 lux).",
                kelvinToLinearRec709(4100.0f), 0.27f, kDefaultMoonAngularRadiusRadians),
            makePhotometric("cool-moonlight",
                "Cool Moonlight (0.50 lux, 7500K)",
                "Cinematic cool night moonlight with Purkinje blue shift.",
                kelvinToLinearRec709(7500.0f), 0.50f, kDefaultMoonAngularRadiusRadians),
            makePhotometric("bright-artistic-moon",
                "Bright Artistic Moon (5.0 lux, 7000K)",
                "Elevated moonlight for night scenes with higher exposure floors.",
                kelvinToLinearRec709(7000.0f), 5.0f, 0.00524f),
        }};
    }();
    return kPresets;
}

} // namespace metallic::environment
