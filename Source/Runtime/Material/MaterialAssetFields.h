#pragma once

#include "Runtime/Scene/Scene.h"
#include <array>

namespace metallic::material::detail {

using scene::RenderMaterial;
struct ScalarField
{
    const char* name;
    float RenderMaterial::* member;
    double minimum;
    double maximum;
};
inline constexpr std::array kScalars{
    ScalarField{"metalness", &RenderMaterial::metallicFactor, 0, 1},
    ScalarField{"roughness", &RenderMaterial::roughnessFactor, 0, 1},
    ScalarField{"alphaCutoff", &RenderMaterial::alphaCutoff, 0, 1},
    ScalarField{"thinFabricGrazing", &RenderMaterial::thinFabricGrazing, 0, 4},
    ScalarField{"thinFabricDenier", &RenderMaterial::thinFabricDenier, 0, 120},
    ScalarField{"normalScale", &RenderMaterial::normalTextureScale, -3.4028234663852886e38, 3.4028234663852886e38},
    ScalarField{"displacementMagnitude", &RenderMaterial::displacementMagnitude, -3.4028234663852886e38, 3.4028234663852886e38},
    ScalarField{"displacementCenter", &RenderMaterial::displacementCenter, 0, 1},
    ScalarField{"occlusionStrength", &RenderMaterial::occlusionTextureStrength, 0, 1},
    ScalarField{"specularWeight", &RenderMaterial::specularFactor, 0, 1},
    ScalarField{"transmission", &RenderMaterial::transmissionFactor, 0, 1},
    ScalarField{"ior", &RenderMaterial::ior, 1, 3.4028234663852886e38},
    ScalarField{"thickness", &RenderMaterial::thicknessFactor, 0, 3.4028234663852886e38},
    ScalarField{"attenuationDistance", &RenderMaterial::attenuationDistance, 0, 3.4028234663852886e38},
    ScalarField{"diffuseTransmission", &RenderMaterial::diffuseTransmissionFactor, 0, 1},
};
struct ColorField
{
    const char* name;
    float3 RenderMaterial::* member;
    double maximum;
};
// RTXCRChiang.DOTS uses the normalized melanin absorption model. Base color
// and the Far Field diffuse extension are deliberately not editable there;
// RTXCRFarField.DOTS exposes the Far Field diffuse extension and selectable
// absorption models (normalizedMelanin, color, physicsMelanin).
inline constexpr std::array kFiberScalars{
    ScalarField{"melanin", &RenderMaterial::rtxcrHairMelanin, 0, 1},
    ScalarField{"melaninRedness", &RenderMaterial::rtxcrHairMelaninRedness, 0, 1},
    ScalarField{"longitudinalRoughness", &RenderMaterial::rtxcrHairLongitudinalRoughness, 0.02f, 1},
    ScalarField{"azimuthalRoughness", &RenderMaterial::rtxcrHairAzimuthalRoughness, 0.02f, 1},
    ScalarField{"hairIor", &RenderMaterial::rtxcrHairIor, 1.01f, 3},
    ScalarField{"cuticleAngle", &RenderMaterial::rtxcrHairCuticleAngleDegrees, -10, 10},
};
inline constexpr std::array kFarFieldExtraScalars{
    ScalarField{"diffuseReflectionWeight", &RenderMaterial::rtxcrHairDiffuseReflectionWeight, 0, 1},
};
inline constexpr std::array kFarFieldColors{
    ColorField{"hairBaseColor", &RenderMaterial::rtxcrHairBaseColor, 1},
    ColorField{"diffuseReflectionTint", &RenderMaterial::rtxcrHairDiffuseReflectionTint, 1},
};
inline constexpr std::array kColors{
    ColorField{"emission", &RenderMaterial::emissiveFactor, 3.4028234663852886e38},
    ColorField{"specularColor", &RenderMaterial::specularColorFactor, 1},
    ColorField{"attenuationColor", &RenderMaterial::attenuationColor, 1},
    ColorField{"diffuseTransmissionColor", &RenderMaterial::diffuseTransmissionColor, 1},
};
inline constexpr std::array kTextures{
    std::pair{"baseColorTexture", &RenderMaterial::baseColorTexture},
    std::pair{"metallicRoughnessTexture", &RenderMaterial::metallicRoughnessTexture},
    std::pair{"normalTexture", &RenderMaterial::normalTexture},
    std::pair{"displacementTexture", &RenderMaterial::displacementTexture},
    std::pair{"occlusionTexture", &RenderMaterial::occlusionTexture},
    std::pair{"emissiveTexture", &RenderMaterial::emissiveTexture},
    std::pair{"transmissionTexture", &RenderMaterial::transmissionTexture},
    std::pair{"thicknessTexture", &RenderMaterial::thicknessTexture},
    std::pair{"diffuseTransmissionTexture", &RenderMaterial::diffuseTransmissionTexture},
    std::pair{"diffuseTransmissionColorTexture", &RenderMaterial::diffuseTransmissionColorTexture},
    std::pair{"specularTexture", &RenderMaterial::specularTexture},
    std::pair{"specularColorTexture", &RenderMaterial::specularColorTexture},
};
inline constexpr std::array<const char*, scene::kMaterialCustomTextureSlots> kCustomTextureNames{
    "customTexture0", "customTexture1", "customTexture2", "customTexture3",
    "customTexture4", "customTexture5", "customTexture6", "customTexture7",
};

} // namespace metallic::material::detail
