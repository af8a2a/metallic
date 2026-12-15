#pragma once

#include "Runtime/Render/Core/ColorSpace.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace metallic::scene {

enum class USDColorDiagnosticCategory : uint8_t {
    UnsupportedMaterialXDocument,
    UnsupportedSurfaceShader,
    UnsupportedShaderNode,
    UnsupportedTextureColorSpace,
    TextureSemanticMismatch,
    UnsupportedAttributeColorSpace,
    UnsupportedTextureScaleBias,
};

enum class USDSurfaceShaderSupport : uint8_t {
    SupportedUsdPreviewSurface,
    UnsupportedMaterialXSurface,
    UnsupportedSurfaceShader,
    MissingSurfaceShader,
};

enum class USDShaderNodeSupport : uint8_t {
    SupportedUsdUVTexture,
    UnsupportedMaterialXNode,
    UnsupportedColorTransformNode,
    UnsupportedShaderNode,
};

struct USDColorDiagnostic {
    USDColorDiagnosticCategory category = USDColorDiagnosticCategory::UnsupportedSurfaceShader;
    std::string primPath;
    std::string shaderPath;
    std::string inputName;
    std::string declaredValue;
    std::string reason;

    std::string format() const;
};

std::string_view usdColorDiagnosticCategoryName(USDColorDiagnosticCategory category) noexcept;

bool isMaterialXDocumentPath(const std::filesystem::path& path);
std::string formatUnsupportedMaterialXFileDiagnostic(const std::filesystem::path& path);

USDSurfaceShaderSupport classifyUsdSurfaceShader(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view shaderId,
    std::string_view renderContext,
    std::optional<USDColorDiagnostic>& outDiagnostic);

USDShaderNodeSupport classifyUsdInputShaderNode(
    std::string_view materialPrimPath,
    std::string_view inputName,
    std::string_view shaderPrimPath,
    std::string_view shaderId,
    std::optional<USDColorDiagnostic>& outDiagnostic);

bool resolveUsdTextureSourceColorSpace(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view inputName,
    std::string_view sourceColorSpaceToken,
    std::string_view fileAttributeColorSpaceToken,
    render::TextureSemantic semantic,
    render::ColorSpaceDesc& outSpace,
    std::optional<USDColorDiagnostic>& outDiagnostic);

bool validateUsdColorFactorColorSpace(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view inputName,
    std::string_view colorSpaceToken,
    std::optional<USDColorDiagnostic>& outDiagnostic);

bool validateUsdUVTextureScaleBias(
    std::string_view materialPrimPath,
    std::string_view shaderPrimPath,
    std::string_view inputName,
    const std::array<float, 4>& scale,
    const std::array<float, 4>& bias,
    bool isNormalInput,
    std::optional<USDColorDiagnostic>& outDiagnostic);

} // namespace metallic::scene
