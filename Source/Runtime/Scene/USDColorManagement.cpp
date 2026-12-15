#include "Runtime/Scene/USDColorManagement.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace metallic::scene {
namespace {
namespace usd_color_detail {

std::string_view trimAscii(std::string_view text) noexcept
{
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    return text;
}

std::string toLowerAscii(std::string_view text)
{
    std::string result(text.size(), '\0');
    std::transform(text.begin(), text.end(), result.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return result;
}

bool startsWithCaseInsensitive(std::string_view text, std::string_view prefix) noexcept
{
    if (text.size() < prefix.size()) {
        return false;
    }
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(text[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool containsCaseInsensitive(std::string_view haystack, std::string_view needle) noexcept
{
    if (needle.empty() || haystack.size() < needle.size()) {
        return false;
    }
    for (size_t offset = 0; offset + needle.size() <= haystack.size(); ++offset) {
        if (startsWithCaseInsensitive(haystack.substr(offset), needle)) {
            return true;
        }
    }
    return false;
}

bool isMaterialXShaderId(std::string_view shaderId) noexcept
{
    return startsWithCaseInsensitive(shaderId, "ND_") ||
        startsWithCaseInsensitive(shaderId, "mtlx:") ||
        containsCaseInsensitive(shaderId, "open_pbr") ||
        containsCaseInsensitive(shaderId, "standard_surface");
}

bool isColorTransformShaderId(std::string_view shaderId) noexcept
{
    return startsWithCaseInsensitive(shaderId, "ND_convert_") ||
        startsWithCaseInsensitive(shaderId, "ND_srgb_") ||
        startsWithCaseInsensitive(shaderId, "ND_lin_") ||
        startsWithCaseInsensitive(shaderId, "ND_aces") ||
        containsCaseInsensitive(shaderId, "ocio") ||
        containsCaseInsensitive(shaderId, "colorspace") ||
        containsCaseInsensitive(shaderId, "color_space") ||
        containsCaseInsensitive(shaderId, "colorcorrect") ||
        containsCaseInsensitive(shaderId, "hsvadjust") ||
        containsCaseInsensitive(shaderId, "luminance");
}

bool isRawDataToken(std::string_view normalized) noexcept
{
    return normalized.empty() ||
        normalized == "auto" ||
        normalized == "raw" ||
        normalized == "data" ||
        normalized == "identity";
}

bool parseSupportedUsdColorSpaceToken(
    std::string_view normalized,
    render::ColorSpaceDesc& outSpace) noexcept
{
    if (normalized == "srgb" ||
        normalized == "srgb_texture" ||
        normalized == "srgb_rec709_scene" ||
        normalized == "srgb_rec709") {
        outSpace = render::ksRGB;
        return true;
    }
    if (normalized == "raw" ||
        normalized == "lin_rec709" ||
        normalized == "lin_rec709_scene" ||
        normalized == "lin_srgb" ||
        normalized == "lin_srgb_scene" ||
        normalized == "linear_rec709" ||
        normalized == "linear_srgb") {
        outSpace = render::kLinearRec709;
        return true;
    }
    if (normalized == "acescg" ||
        normalized == "lin_ap1" ||
        normalized == "lin_ap1_scene") {
        outSpace = render::kACEScg;
        return true;
    }
    if (normalized == "lin_ap0" ||
        normalized == "lin_ap0_scene" ||
        normalized == "aces2065_1" ||
        normalized == "aces2065-1") {
        outSpace = render::ColorSpaceDesc{
            render::ColorPrimaries::ACESAP0,
            render::WhitePoint::ACESD60,
            render::TransferFunction::Linear,
        };
        return true;
    }
    if (normalized == "lin_rec2020" ||
        normalized == "lin_rec2020_scene") {
        outSpace = render::ColorSpaceDesc{
            render::ColorPrimaries::Rec2020,
            render::WhitePoint::D65,
            render::TransferFunction::Linear,
        };
        return true;
    }
    return false;
}

bool isSupportedColorFactorToken(std::string_view normalized) noexcept
{
    return normalized.empty() ||
        normalized == "auto" ||
        normalized == "raw" ||
        normalized == "identity" ||
        normalized == "lin_rec709" ||
        normalized == "lin_rec709_scene" ||
        normalized == "lin_srgb" ||
        normalized == "lin_srgb_scene" ||
        normalized == "linear_rec709" ||
        normalized == "linear_srgb";
}

bool vec4Near(const std::array<float, 4>& actual, const std::array<float, 4>& target) noexcept
{
    constexpr float kEpsilon = 1e-5f;
    for (size_t i = 0; i < 4u; ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - target[i]) > kEpsilon) {
            return false;
        }
    }
    return true;
}

std::string formatVec4(const std::array<float, 4>& v)
{
    char buffer[96]{};
    std::snprintf(
        buffer,
        sizeof(buffer),
        "(%.4g,%.4g,%.4g,%.4g)",
        static_cast<double>(v[0]),
        static_cast<double>(v[1]),
        static_cast<double>(v[2]),
        static_cast<double>(v[3]));
    return std::string(buffer);
}

} // namespace usd_color_detail
} // namespace

std::string_view usdColorDiagnosticCategoryName(USDColorDiagnosticCategory category) noexcept
{
    switch (category) {
    case USDColorDiagnosticCategory::UnsupportedMaterialXDocument:
        return "UnsupportedMaterialXDocument";
    case USDColorDiagnosticCategory::UnsupportedSurfaceShader:
        return "UnsupportedSurfaceShader";
    case USDColorDiagnosticCategory::UnsupportedShaderNode:
        return "UnsupportedShaderNode";
    case USDColorDiagnosticCategory::UnsupportedTextureColorSpace:
        return "UnsupportedTextureColorSpace";
    case USDColorDiagnosticCategory::TextureSemanticMismatch:
        return "TextureSemanticMismatch";
    case USDColorDiagnosticCategory::UnsupportedAttributeColorSpace:
        return "UnsupportedAttributeColorSpace";
    case USDColorDiagnosticCategory::UnsupportedTextureScaleBias:
        return "UnsupportedTextureScaleBias";
    }
    return "Unknown";
}

std::string USDColorDiagnostic::format() const
{
    std::string out = "[USDColorManagement][";
    out += usdColorDiagnosticCategoryName(category);
    out += ']';
    if (!primPath.empty()) {
        out += " prim='";
        out += primPath;
        out += '\'';
    }
    if (!shaderPath.empty()) {
        out += " shader='";
        out += shaderPath;
        out += '\'';
    }
    if (!inputName.empty()) {
        out += " input='";
        out += inputName;
        out += '\'';
    }
    if (!declaredValue.empty()) {
        out += " value='";
        out += declaredValue;
        out += '\'';
    }
    if (!reason.empty()) {
        out += ": ";
        out += reason;
    }
    return out;
}

bool isMaterialXDocumentPath(const std::filesystem::path& path)
{
    return usd_color_detail::toLowerAscii(path.extension().string()) == ".mtlx";
}

std::string formatUnsupportedMaterialXFileDiagnostic(const std::filesystem::path& path)
{
    USDColorDiagnostic diag{
        .category = USDColorDiagnosticCategory::UnsupportedMaterialXDocument,
        .primPath = path.generic_string(),
        .shaderPath = {},
        .inputName = {},
        .declaredValue = ".mtlx",
        .reason = "Standalone MaterialX (.mtlx) documents are not supported by runtime Scene::load "
                  "(PXR_ENABLE_MATERIALX_SUPPORT=OFF); author UsdPreviewSurface or glTF/Metallic MaterialAsset instead",
    };
    return diag.format();
}

USDSurfaceShaderSupport classifyUsdSurfaceShader(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view shaderId,
    std::string_view renderContext,
    std::optional<USDColorDiagnostic>& outDiagnostic)
{
    outDiagnostic.reset();
    const std::string_view trimmedId = usd_color_detail::trimAscii(shaderId);
    const std::string_view trimmedCtx = usd_color_detail::trimAscii(renderContext);
    const std::string normCtx = usd_color_detail::toLowerAscii(trimmedCtx);
    const bool universalCtx = normCtx.empty() || normCtx == "universal";

    if (trimmedId == "UsdPreviewSurface" && universalCtx) {
        return USDSurfaceShaderSupport::SupportedUsdPreviewSurface;
    }

    const std::string outputSlot = universalCtx
        ? std::string("outputs:surface")
        : ("outputs:" + std::string(trimmedCtx) + ":surface");

    if (normCtx == "mtlx" || usd_color_detail::isMaterialXShaderId(trimmedId)) {
        outDiagnostic = USDColorDiagnostic{
            .category = USDColorDiagnosticCategory::UnsupportedSurfaceShader,
            .primPath = std::string(materialPrimPath),
            .shaderPath = std::string(shaderPrimPath),
            .inputName = outputSlot,
            .declaredValue = !trimmedId.empty() ? std::string(trimmedId) : std::string(trimmedCtx),
            .reason = "MaterialX surface shaders are not supported (PXR_ENABLE_MATERIALX_SUPPORT=OFF); "
                      "only universal UsdPreviewSurface is lowered",
        };
        return USDSurfaceShaderSupport::UnsupportedMaterialXSurface;
    }

    if (!trimmedId.empty() || !shaderPrimPath.empty()) {
        outDiagnostic = USDColorDiagnostic{
            .category = USDColorDiagnosticCategory::UnsupportedSurfaceShader,
            .primPath = std::string(materialPrimPath),
            .shaderPath = std::string(shaderPrimPath),
            .inputName = outputSlot,
            .declaredValue = std::string(trimmedId),
            .reason = "Unsupported USD surface shader; only universal UsdPreviewSurface is supported",
        };
        return USDSurfaceShaderSupport::UnsupportedSurfaceShader;
    }

    outDiagnostic = USDColorDiagnostic{
        .category = USDColorDiagnosticCategory::UnsupportedSurfaceShader,
        .primPath = std::string(materialPrimPath),
        .shaderPath = {},
        .inputName = "outputs:surface",
        .declaredValue = {},
        .reason = "USD material has no bound UsdPreviewSurface shader",
    };
    return USDSurfaceShaderSupport::MissingSurfaceShader;
}

USDShaderNodeSupport classifyUsdInputShaderNode(
    std::string_view materialPrimPath,
    std::string_view inputName,
    std::string_view shaderPrimPath,
    std::string_view shaderId,
    std::optional<USDColorDiagnostic>& outDiagnostic)
{
    outDiagnostic.reset();
    const std::string_view trimmedId = usd_color_detail::trimAscii(shaderId);
    if (trimmedId == "UsdUVTexture") {
        return USDShaderNodeSupport::SupportedUsdUVTexture;
    }

    if (usd_color_detail::isColorTransformShaderId(trimmedId)) {
        outDiagnostic = USDColorDiagnostic{
            .category = USDColorDiagnosticCategory::UnsupportedShaderNode,
            .primPath = std::string(materialPrimPath),
            .shaderPath = std::string(shaderPrimPath),
            .inputName = std::string(inputName),
            .declaredValue = std::string(trimmedId),
            .reason = "Shader-graph color-space/OCIO transform nodes are not supported; "
                      "author UsdUVTexture.inputs:sourceColorSpace or OpenEXR chromaticities instead",
        };
        return USDShaderNodeSupport::UnsupportedColorTransformNode;
    }

    if (usd_color_detail::isMaterialXShaderId(trimmedId)) {
        outDiagnostic = USDColorDiagnostic{
            .category = USDColorDiagnosticCategory::UnsupportedShaderNode,
            .primPath = std::string(materialPrimPath),
            .shaderPath = std::string(shaderPrimPath),
            .inputName = std::string(inputName),
            .declaredValue = std::string(trimmedId),
            .reason = "MaterialX shader graph nodes are not supported on UsdPreviewSurface inputs; "
                      "only direct UsdUVTexture bindings are lowered",
        };
        return USDShaderNodeSupport::UnsupportedMaterialXNode;
    }

    outDiagnostic = USDColorDiagnostic{
        .category = USDColorDiagnosticCategory::UnsupportedShaderNode,
        .primPath = std::string(materialPrimPath),
        .shaderPath = std::string(shaderPrimPath),
        .inputName = std::string(inputName),
        .declaredValue = std::string(trimmedId),
        .reason = "Unsupported connected USD shader node; only UsdUVTexture is lowered on material inputs",
    };
    return USDShaderNodeSupport::UnsupportedShaderNode;
}

bool resolveUsdTextureSourceColorSpace(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view inputName,
    std::string_view sourceColorSpaceToken,
    std::string_view fileAttributeColorSpaceToken,
    render::TextureSemantic semantic,
    render::ColorSpaceDesc& outSpace,
    std::optional<USDColorDiagnostic>& outDiagnostic)
{
    outDiagnostic.reset();
    const std::string_view trimmedSource = usd_color_detail::trimAscii(sourceColorSpaceToken);
    const std::string_view trimmedFile = usd_color_detail::trimAscii(fileAttributeColorSpaceToken);
    const std::string normSource = usd_color_detail::toLowerAscii(trimmedSource);
    const std::string normFile = usd_color_detail::toLowerAscii(trimmedFile);

    if (semantic == render::TextureSemantic::Data) {
        outSpace = render::kLinearRec709;
        const auto checkDataToken = [&](std::string_view rawToken, std::string_view normToken, std::string_view sourceKind) -> bool {
            if (usd_color_detail::isRawDataToken(normToken)) {
                return true;
            }
            render::ColorSpaceDesc parsedColorSpace{};
            if (usd_color_detail::parseSupportedUsdColorSpaceToken(normToken, parsedColorSpace)) {
                outDiagnostic = USDColorDiagnostic{
                    .category = USDColorDiagnosticCategory::TextureSemanticMismatch,
                    .primPath = std::string(materialPrimPath),
                    .shaderPath = std::string(shaderPrimPath),
                    .inputName = std::string(inputName),
                    .declaredValue = std::string(rawToken),
                    .reason = "Data-semantic slot ignores non-raw " + std::string(sourceKind) +
                              " and preserves linear Data semantics",
                };
                return false;
            }
            outDiagnostic = USDColorDiagnostic{
                .category = USDColorDiagnosticCategory::UnsupportedTextureColorSpace,
                .primPath = std::string(materialPrimPath),
                .shaderPath = std::string(shaderPrimPath),
                .inputName = std::string(inputName),
                .declaredValue = std::string(rawToken),
                .reason = "Unsupported " + std::string(sourceKind) +
                          " on Data-semantic slot; linear Data semantics preserved",
            };
            return false;
        };

        if (!checkDataToken(trimmedSource, normSource, "UsdUVTexture inputs:sourceColorSpace")) {
            return false;
        }
        if (!checkDataToken(trimmedFile, normFile, "inputs:file colorSpace metadata")) {
            return false;
        }
        return true;
    }

    const bool hasExplicitSource = !normSource.empty() && normSource != "auto";
    const bool hasExplicitFile = !normFile.empty() && normFile != "auto";
    if (!hasExplicitSource && !hasExplicitFile) {
        outSpace = render::ksRGB;
        return true;
    }

    if (hasExplicitSource) {
        render::ColorSpaceDesc sourceSpace{};
        if (!usd_color_detail::parseSupportedUsdColorSpaceToken(normSource, sourceSpace)) {
            outSpace = render::ksRGB;
            outDiagnostic = USDColorDiagnostic{
                .category = USDColorDiagnosticCategory::UnsupportedTextureColorSpace,
                .primPath = std::string(materialPrimPath),
                .shaderPath = std::string(shaderPrimPath),
                .inputName = std::string(inputName),
                .declaredValue = std::string(trimmedSource),
                .reason = "Unsupported UsdUVTexture inputs:sourceColorSpace; supported color spaces are "
                          "auto, sRGB/srgb_texture/srgb_rec709_scene, raw/lin_rec709/lin_rec709_scene/lin_srgb, "
                          "acescg/lin_ap1/lin_ap1_scene, lin_ap0/lin_ap0_scene/aces2065_1, lin_rec2020/lin_rec2020_scene",
            };
            return false;
        }
        outSpace = sourceSpace;

        if (hasExplicitFile) {
            render::ColorSpaceDesc fileSpace{};
            if (!usd_color_detail::parseSupportedUsdColorSpaceToken(normFile, fileSpace)) {
                outDiagnostic = USDColorDiagnostic{
                    .category = USDColorDiagnosticCategory::UnsupportedTextureColorSpace,
                    .primPath = std::string(materialPrimPath),
                    .shaderPath = std::string(shaderPrimPath),
                    .inputName = std::string(inputName),
                    .declaredValue = std::string(trimmedFile),
                    .reason = "Unsupported UsdUVTexture inputs:file colorSpace metadata; using inputs:sourceColorSpace",
                };
                return false;
            }
            if (fileSpace != sourceSpace) {
                outDiagnostic = USDColorDiagnostic{
                    .category = USDColorDiagnosticCategory::UnsupportedTextureColorSpace,
                    .primPath = std::string(materialPrimPath),
                    .shaderPath = std::string(shaderPrimPath),
                    .inputName = std::string(inputName),
                    .declaredValue = std::string(trimmedSource) + " vs file(colorSpace)=" + std::string(trimmedFile),
                    .reason = "Conflicting UsdUVTexture inputs:sourceColorSpace and inputs:file colorSpace metadata; "
                              "inputs:sourceColorSpace takes precedence",
                };
                return false;
            }
        }
        return true;
    }

    render::ColorSpaceDesc fileSpace{};
    if (!usd_color_detail::parseSupportedUsdColorSpaceToken(normFile, fileSpace)) {
        outSpace = render::ksRGB;
        outDiagnostic = USDColorDiagnostic{
            .category = USDColorDiagnosticCategory::UnsupportedTextureColorSpace,
            .primPath = std::string(materialPrimPath),
            .shaderPath = std::string(shaderPrimPath),
            .inputName = std::string(inputName),
            .declaredValue = std::string(trimmedFile),
            .reason = "Unsupported OpenUSD inputs:file / ColorSpaceAPI colorSpace metadata; supported color spaces are "
                      "auto, sRGB/srgb_texture/srgb_rec709_scene, raw/lin_rec709/lin_rec709_scene/lin_srgb, "
                      "acescg/lin_ap1/lin_ap1_scene, lin_ap0/lin_ap0_scene/aces2065_1, lin_rec2020/lin_rec2020_scene",
        };
        return false;
    }
    outSpace = fileSpace;
    return true;
}

bool validateUsdColorFactorColorSpace(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view inputName,
    std::string_view colorSpaceToken,
    std::optional<USDColorDiagnostic>& outDiagnostic)
{
    outDiagnostic.reset();
    const std::string_view trimmed = usd_color_detail::trimAscii(colorSpaceToken);
    const std::string normalized = usd_color_detail::toLowerAscii(trimmed);
    if (usd_color_detail::isSupportedColorFactorToken(normalized)) {
        return true;
    }
    outDiagnostic = USDColorDiagnostic{
        .category = USDColorDiagnosticCategory::UnsupportedAttributeColorSpace,
        .primPath = std::string(materialPrimPath),
        .shaderPath = std::string(shaderPrimPath),
        .inputName = std::string(inputName),
        .declaredValue = std::string(trimmed),
        .reason = "UsdPreviewSurface color factors are imported in authoring linear Rec.709; "
                  "non-Rec.709 or non-linear attribute/ColorSpaceAPI metadata is not converted on scalar factors",
    };
    return false;
}

bool validateUsdUVTextureScaleBias(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view inputName,
    const std::array<float, 4>& scale,
    const std::array<float, 4>& bias,
    bool isNormalInput,
    std::optional<USDColorDiagnostic>& outDiagnostic)
{
    outDiagnostic.reset();
    constexpr std::array<float, 4> kIdentityScale{1.0f, 1.0f, 1.0f, 1.0f};
    constexpr std::array<float, 4> kIdentityBias{0.0f, 0.0f, 0.0f, 0.0f};
    if (usd_color_detail::vec4Near(scale, kIdentityScale) && usd_color_detail::vec4Near(bias, kIdentityBias)) {
        return true;
    }

    if (isNormalInput) {
        constexpr std::array<float, 4> kNormalScaleRgb{2.0f, 2.0f, 2.0f, 1.0f};
        constexpr std::array<float, 4> kNormalBiasRgb{-1.0f, -1.0f, -1.0f, 0.0f};
        constexpr std::array<float, 4> kNormalScaleRgba{2.0f, 2.0f, 2.0f, 2.0f};
        constexpr std::array<float, 4> kNormalBiasRgba{-1.0f, -1.0f, -1.0f, -1.0f};
        if ((usd_color_detail::vec4Near(scale, kNormalScaleRgb) && usd_color_detail::vec4Near(bias, kNormalBiasRgb)) ||
            (usd_color_detail::vec4Near(scale, kNormalScaleRgba) && usd_color_detail::vec4Near(bias, kNormalBiasRgba))) {
            return true;
        }
    }

    outDiagnostic = USDColorDiagnostic{
        .category = USDColorDiagnosticCategory::UnsupportedTextureScaleBias,
        .primPath = std::string(materialPrimPath),
        .shaderPath = std::string(shaderPrimPath),
        .inputName = std::string(inputName),
        .declaredValue = "scale=" + usd_color_detail::formatVec4(scale) + " bias=" + usd_color_detail::formatVec4(bias),
        .reason = "Non-identity UsdUVTexture inputs:scale/inputs:bias transforms are not applied at runtime",
    };
    return false;
}

} // namespace metallic::scene
