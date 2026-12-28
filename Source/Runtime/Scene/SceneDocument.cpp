#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/IO/DocumentFile.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Material/MaterialAssetFields.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <format>
#include <limits>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>

#include <json.hpp>

namespace metallic::scene {
namespace {

constexpr int kSceneDocumentVersion = 4;
constexpr int kSingleSourceSceneDocumentVersion = 3;
constexpr int kOldestSceneDocumentVersion = 1;
constexpr std::string_view kSceneDocumentSuffix = ".metallic_scene.json";

constexpr std::array kTerrainPrototypeKeys{"rockPrototype", "vegetationPrototype"};
constexpr std::array<std::string_view, 2> kTerrainKindNames{"rock", "vegetation"};
constexpr std::array kTerrainObjectNames{"Terrain Rock", "Terrain Vegetation"};

bool readTerrainPlacements(const nlohmann::json& values, std::vector<TerrainPlacement>& placements)
{
    if (!values.is_array()) {
        return false;
    }
    std::unordered_set<uint64_t> ids;
    for (const auto& value : values) {
        if (!value.is_object() || !value.contains("id") || !value["id"].is_number_unsigned() ||
            !value.contains("kind") || !value["kind"].is_string() || !value.contains("xz")) {
            return false;
        }
        const auto kind = std::ranges::find(kTerrainKindNames, std::string_view(value["kind"].get_ref<const std::string&>()));
        const auto& xz = value["xz"];
        const uint64_t id = value["id"].get<uint64_t>();
        if (kind == kTerrainKindNames.end() || !xz.is_array() || xz.size() != 2 ||
            !xz[0].is_number() || !xz[1].is_number() || id == 0 || !ids.insert(id).second) {
            return false;
        }
        const float worldX = xz[0].get<float>();
        const float worldZ = xz[1].get<float>();
        if (!std::isfinite(worldX) || !std::isfinite(worldZ)) {
            return false;
        }
        placements.push_back({id, static_cast<TerrainPlacementKind>(kind - kTerrainKindNames.begin()), worldX, worldZ});
    }
    return true;
}

float4x4 terrainPlacementTransform(const TerrainSurfaceSample& surface)
{
    const float3 up = surface.normal;
    const float3 reference = std::abs(up.z) < 0.95f ? float3(0, 0, 1) : float3(1, 0, 0);
    const float3 right = normalize(cross(up, reference));
    const float3 forward = cross(right, up);
    const auto& p = surface.position;
    float4x4 result = float4x4::Identity();
    result.a00 = right.x; result.a10 = right.y; result.a20 = right.z;
    result.a01 = up.x; result.a11 = up.y; result.a21 = up.z;
    result.a02 = forward.x; result.a12 = forward.y; result.a22 = forward.z;
    result.a03 = p.x; result.a13 = p.y; result.a23 = p.z;
    return result;
}

template <typename Item>
void normalizeWorldItemIdentities(std::vector<Item>& items)
{
    static std::atomic<uint64_t> nextId{1};
    std::unordered_set<uint64_t> identities;
    for (auto& item : items) {
        if (item.stableId == 0 || !identities.insert(item.stableId).second) {
            do { item.stableId = nextId.fetch_add(1, std::memory_order_relaxed); }
            while (!identities.insert(item.stableId).second);
        }
    }
}

bool nearlyEqual(double lhs, double rhs)
{
    constexpr double kEpsilon = 0.000000001;
    return std::isfinite(lhs) && std::isfinite(rhs) && std::abs(lhs - rhs) <= kEpsilon;
}

bool cameraPropertiesNearlyEqualForDocument(
    const CameraProperties& lhs,
    const CameraProperties& rhs)
{
    return lhs.type == rhs.type &&
        nearlyEqual(lhs.yfov, rhs.yfov) &&
        nearlyEqual(lhs.aspectRatio, rhs.aspectRatio) &&
        nearlyEqual(lhs.xmag, rhs.xmag) &&
        nearlyEqual(lhs.ymag, rhs.ymag) &&
        nearlyEqual(lhs.znear, rhs.znear) &&
        nearlyEqual(lhs.zfar, rhs.zfar);
}

bool lightPropertiesNearlyEqualForDocument(
    const LightProperties& lhs,
    const LightProperties& rhs)
{
    constexpr float kColorEpsilon = 0.000001f;
    return lhs.type == rhs.type && lhs.intensityUnit == rhs.intensityUnit &&
        std::abs(lhs.color.x - rhs.color.x) <= kColorEpsilon &&
        std::abs(lhs.color.y - rhs.color.y) <= kColorEpsilon &&
        std::abs(lhs.color.z - rhs.color.z) <= kColorEpsilon &&
        nearlyEqual(lhs.intensity, rhs.intensity) &&
        nearlyEqual(lhs.range, rhs.range) &&
        nearlyEqual(lhs.sourceRadius, rhs.sourceRadius) &&
        nearlyEqual(lhs.volumetricScatteringIntensity, rhs.volumetricScatteringIntensity) &&
        lhs.castVolumetricShadow == rhs.castVolumetricShadow &&
        nearlyEqual(lhs.innerConeAngle, rhs.innerConeAngle) &&
        nearlyEqual(lhs.outerConeAngle, rhs.outerConeAngle);
}

const char* cameraTypeDocumentName(CameraType type)
{
    return type == CameraType::Orthographic ? "orthographic" : "perspective";
}

bool readOptionalFiniteNumber(
    const nlohmann::json& object,
    const char* key,
    double& value,
    std::string& reason)
{
    if (!object.contains(key)) {
        return true;
    }
    if (!object[key].is_number()) {
        reason = std::string(key) + " must be a number";
        return false;
    }
    value = object[key].get<double>();
    if (!std::isfinite(value)) {
        reason = std::string(key) + " must be finite";
        return false;
    }
    return true;
}

bool readOptionalColor(
    const nlohmann::json& object,
    float3& color,
    std::string& reason)
{
    if (!object.contains("color")) {
        return true;
    }
    const nlohmann::json& value = object["color"];
    if (!value.is_array() || value.size() != 3u) {
        reason = "color must be a three-number array";
        return false;
    }
    for (size_t index = 0; index < 3; ++index) {
        if (!value[index].is_number()) {
            reason = "color must be a three-number array";
            return false;
        }
    }
    color = float3(
        value[0].get<float>(),
        value[1].get<float>(),
        value[2].get<float>());
    if (!std::isfinite(color.x) || !std::isfinite(color.y) || !std::isfinite(color.z)) {
        reason = "color must be finite";
        return false;
    }
    return true;
}

bool parseCameraProperties(
    const nlohmann::json& value,
    const CameraProperties& current,
    CameraProperties& properties,
    std::string& reason)
{
    if (!value.is_object()) {
        reason = "camera override must be an object";
        return false;
    }
    if (!value.contains("type") || !value["type"].is_string() ||
        value["type"].get<std::string>() != cameraTypeDocumentName(current.type)) {
        reason = "camera type no longer matches the source";
        return false;
    }
    properties = current;
    if (!readOptionalFiniteNumber(value, "znear", properties.znear, reason) ||
        !readOptionalFiniteNumber(value, "zfar", properties.zfar, reason)) {
        return false;
    }
    if (current.type == CameraType::Perspective) {
        if (value.contains("xmag") || value.contains("ymag")) {
            reason = "perspective cameras do not support orthographic magnification";
            return false;
        }
        return readOptionalFiniteNumber(value, "yfov", properties.yfov, reason) &&
            readOptionalFiniteNumber(value, "aspectRatio", properties.aspectRatio, reason);
    }
    if (value.contains("yfov") || value.contains("aspectRatio")) {
        reason = "orthographic cameras do not support perspective fields";
        return false;
    }
    return readOptionalFiniteNumber(value, "xmag", properties.xmag, reason) &&
        readOptionalFiniteNumber(value, "ymag", properties.ymag, reason);
}

bool parseLightProperties(
    const nlohmann::json& value,
    const LightProperties& current,
    LightProperties& properties,
    std::string& reason)
{
    if (!value.is_object()) {
        reason = "light override must be an object";
        return false;
    }
    if (!value.contains("type") || !value["type"].is_string() ||
        value["type"].get<std::string>() != current.type) {
        reason = "light type no longer matches the source";
        return false;
    }
    properties = current;
    if (!readOptionalColor(value, properties.color, reason) ||
        !readOptionalFiniteNumber(value, "intensity", properties.intensity, reason)) {
        return false;
    }
    if (value.contains("intensityUnit") &&
        (!value["intensityUnit"].is_string() ||
            !parseLightUnit(value["intensityUnit"].get<std::string>(), properties.intensityUnit))) {
        reason = "intensityUnit must be si, lux, candela, lumens or ev100";
        return false;
    }
    if (current.type == "directional") {
        if (value.contains("range") || value.contains("sourceRadius") || value.contains("volumetricScatteringIntensity") ||
            value.contains("castVolumetricShadow") || value.contains("innerConeAngle") ||
            value.contains("outerConeAngle")) {
            reason = "directional light override contains punctual light properties";
            return false;
        }
        return true;
    }
    if (!readOptionalFiniteNumber(value, "range", properties.range, reason) ||
        !readOptionalFiniteNumber(value, "sourceRadius", properties.sourceRadius, reason) ||
        !readOptionalFiniteNumber(value, "volumetricScatteringIntensity", properties.volumetricScatteringIntensity, reason)) {
        return false;
    }
    if (value.contains("castVolumetricShadow")) {
        if (!value["castVolumetricShadow"].is_boolean()) { reason = "castVolumetricShadow must be a boolean"; return false; }
        properties.castVolumetricShadow = value["castVolumetricShadow"].get<bool>();
    }
    if (current.type == "spot") {
        return readOptionalFiniteNumber(
                   value,
                   "innerConeAngle",
                   properties.innerConeAngle,
                   reason) &&
            readOptionalFiniteNumber(
                   value,
                   "outerConeAngle",
                   properties.outerConeAngle,
                   reason);
    }
    if (value.contains("innerConeAngle") || value.contains("outerConeAngle")) {
        reason = "non-spot lights do not support cone angles";
        return false;
    }
    return true;
}

constexpr std::array kMaterialScalarFields{
    std::pair{"metallicFactor", &RenderMaterial::metallicFactor},
    std::pair{"roughnessFactor", &RenderMaterial::roughnessFactor},
    std::pair{"alphaCutoff", &RenderMaterial::alphaCutoff},
    std::pair{"thinFabricGrazing", &RenderMaterial::thinFabricGrazing},
    std::pair{"thinFabricDenier", &RenderMaterial::thinFabricDenier},
    std::pair{"normalTextureScale", &RenderMaterial::normalTextureScale},
    std::pair{"displacementMagnitude", &RenderMaterial::displacementMagnitude},
    std::pair{"displacementCenter", &RenderMaterial::displacementCenter},
    std::pair{"occlusionTextureStrength", &RenderMaterial::occlusionTextureStrength},
    std::pair{"specularFactor", &RenderMaterial::specularFactor},
    std::pair{"transmissionFactor", &RenderMaterial::transmissionFactor},
    std::pair{"ior", &RenderMaterial::ior},
    std::pair{"thicknessFactor", &RenderMaterial::thicknessFactor},
    std::pair{"attenuationDistance", &RenderMaterial::attenuationDistance},
    std::pair{"diffuseTransmissionFactor", &RenderMaterial::diffuseTransmissionFactor},
};

constexpr std::array kMaterialColorFields{
    std::pair{"emissiveFactor", &RenderMaterial::emissiveFactor},
    std::pair{"specularColorFactor", &RenderMaterial::specularColorFactor},
    std::pair{"attenuationColor", &RenderMaterial::attenuationColor},
    std::pair{"diffuseTransmissionColor", &RenderMaterial::diffuseTransmissionColor},
};

nlohmann::json serializeMaterialProperties(const RenderMaterial& properties)
{
    nlohmann::json value{
        {"baseColorFactor", {properties.baseColorFactor.x, properties.baseColorFactor.y,
            properties.baseColorFactor.z, properties.baseColorFactor.w}},
        {"alphaMode", properties.alphaMode},
        {"doubleSided", properties.doubleSided},
        {"decalReceiverMask", properties.decalReceiverMask},
        {"unlit", properties.unlit},
        {"featurePolicies", material::serializeFeaturePolicies(properties.featurePolicies)},
    };
    if (properties.toonSurfaceMask != 0u) { value["toonSurfaceMask"] = properties.toonSurfaceMask; }
    for (const auto& [name, member] : kMaterialScalarFields) { value[name] = properties.*member; }
    value["rtxcrHair"] = properties.rtxcrHair;
    if (properties.rtxcrHair) {
        for (const auto& field : material::detail::kFiberScalars) { value[field.name] = properties.*field.member; }
        if (properties.rtxcrHairFarField) {
            value["rtxcrHairFarField"] = true;
            for (const auto& field : material::detail::kFarFieldExtraScalars) { value[field.name] = properties.*field.member; }
            for (const auto& field : material::detail::kFarFieldColors) {
                const float3& c = properties.*field.member;
                value[field.name] = {c.x, c.y, c.z};
            }
        }
        if (properties.rtxcrHairFarField ||
            properties.rtxcrHairAbsorptionModel != RenderMaterial::HairAbsorptionModel::NormalizedMelanin) {
            value["absorptionModel"] =
                properties.rtxcrHairAbsorptionModel == RenderMaterial::HairAbsorptionModel::Color
                    ? "color"
                    : (properties.rtxcrHairAbsorptionModel == RenderMaterial::HairAbsorptionModel::PhysicsMelanin
                        ? "physicsMelanin"
                        : "normalizedMelanin");
        }
    }
    if (!properties.valueProgram.empty()) {
        value["valueProgram"] = properties.valueProgram;
        if (!properties.materialGraphSource.empty()) {
            value["materialGraphSource"] = properties.materialGraphSource;
        }
        value["valueParameters"] = properties.valueParameters;
        if (!properties.valueParameterMetadata.empty()) {
            nlohmann::json metadata = nlohmann::json::array();
            for (const auto& entry : properties.valueParameterMetadata) {
                metadata.push_back({
                    {"slot", entry.slot},
                    {"name", entry.name},
                    {"type", entry.type},
                    {"min", entry.minimum},
                    {"max", entry.maximum},
                });
            }
            value["valueParameterMetadata"] = std::move(metadata);
        }
    }
    for (const auto& [name, member] : kMaterialColorFields) {
        const float3& color = properties.*member;
        value[name] = {color.x, color.y, color.z};
    }
    return value;
}

bool parseMaterialProperties(const nlohmann::json& value, RenderMaterial& properties, std::string& reason)
{
    if (!value.is_object()) { reason = "properties must be an object"; return false; }
    if (value.contains("rtxcrHair")) {
        if (!value["rtxcrHair"].is_boolean()) { reason = "rtxcrHair must be a boolean"; return false; }
        properties.rtxcrHair = value["rtxcrHair"].get<bool>();
    }
    if (value.contains("rtxcrHairFarField")) {
        if (!value["rtxcrHairFarField"].is_boolean()) { reason = "rtxcrHairFarField must be a boolean"; return false; }
        properties.rtxcrHairFarField = value["rtxcrHairFarField"].get<bool>();
    }
    if (value.contains("absorptionModel")) {
        if (!value["absorptionModel"].is_string()) { reason = "absorptionModel must be a string"; return false; }
        const auto model = value["absorptionModel"].get<std::string>();
        if (model == "normalizedMelanin") {
            properties.rtxcrHairAbsorptionModel = RenderMaterial::HairAbsorptionModel::NormalizedMelanin;
        } else if (model == "color") {
            properties.rtxcrHairAbsorptionModel = RenderMaterial::HairAbsorptionModel::Color;
        } else if (model == "physicsMelanin") {
            properties.rtxcrHairAbsorptionModel = RenderMaterial::HairAbsorptionModel::PhysicsMelanin;
        } else {
            reason = "Unsupported hair absorptionModel: " + model;
            return false;
        }
    }
    for (const auto& field : material::detail::kFiberScalars) {
        double number = properties.*field.member;
        if (!readOptionalFiniteNumber(value, field.name, number, reason)) { return false; }
        properties.*field.member = static_cast<float>(number);
    }
    for (const auto& field : material::detail::kFarFieldExtraScalars) {
        double number = properties.*field.member;
        if (!readOptionalFiniteNumber(value, field.name, number, reason)) { return false; }
        properties.*field.member = static_cast<float>(number);
    }
    for (const auto& field : material::detail::kFarFieldColors) {
        if (value.contains(field.name) && !readOptionalColor(nlohmann::json{{"color", value[field.name]}},
                properties.*field.member, reason)) { return false; }
    }
    if (value.contains("featurePolicies") &&
        !material::overlayFeaturePolicies(value["featurePolicies"], properties.featurePolicies, reason)) { return false; }
    if (value.contains("valueProgram")) {
        if (!value["valueProgram"].is_string()) { reason = "valueProgram must be a JSON source string"; return false; }
        properties.valueProgram = value["valueProgram"].get<std::string>();
    }
    if (value.contains("materialGraphSource")) {
        if (!value["materialGraphSource"].is_string()) { reason = "materialGraphSource must be a JSON source string"; return false; }
        properties.materialGraphSource = value["materialGraphSource"].get<std::string>();
    }
    if (value.contains("valueParameters")) {
        const auto& parameters = value["valueParameters"];
        if (!parameters.is_array() ||
            (parameters.size() != 16 && parameters.size() != kMaterialValueParameterFloats) ||
            !std::all_of(parameters.begin(), parameters.end(), [](const auto& v) { return v.is_number(); })) {
            reason = "valueParameters must contain 16 or 64 numbers"; return false;
        }
        properties.valueParameters = {};
        for (size_t i = 0; i < parameters.size(); ++i) {
            properties.valueParameters[i] = parameters[i].get<float>();
        }
    }
    if (value.contains("valueParameterMetadata")) {
        const auto& metadata = value["valueParameterMetadata"];
        if (!metadata.is_array()) { reason = "valueParameterMetadata must be an array"; return false; }
        std::vector<RenderMaterialValueParameterDesc> parsed;
        parsed.reserve(metadata.size());
        for (const auto& entry : metadata) {
            if (!entry.is_object() || !entry.contains("slot") || !entry["slot"].is_number_unsigned()) {
                reason = "valueParameterMetadata entries require unsigned slot"; return false;
            }
            const auto slot = entry["slot"].get<uint64_t>();
            if (slot >= kMaterialValueParameterSlots) {
                reason = "valueParameterMetadata slot out of range"; return false;
            }
            RenderMaterialValueParameterDesc desc;
            desc.slot = static_cast<uint32_t>(slot);
            if (entry.contains("name")) {
                if (!entry["name"].is_string()) { reason = "valueParameterMetadata name must be a string"; return false; }
                desc.name = entry["name"].get<std::string>();
            }
            if (entry.contains("type")) {
                if (!entry["type"].is_string()) { reason = "valueParameterMetadata type must be a string"; return false; }
                desc.type = entry["type"].get<std::string>();
            }
            if (entry.contains("min")) {
                if (!entry["min"].is_number()) { reason = "valueParameterMetadata min must be numeric"; return false; }
                desc.minimum = entry["min"].get<float>();
            }
            if (entry.contains("max")) {
                if (!entry["max"].is_number()) { reason = "valueParameterMetadata max must be numeric"; return false; }
                desc.maximum = entry["max"].get<float>();
            }
            parsed.push_back(std::move(desc));
        }
        properties.valueParameterMetadata = std::move(parsed);
    }
    for (const auto& [name, member] : kMaterialScalarFields) {
        double number = properties.*member;
        if (!readOptionalFiniteNumber(value, name, number, reason)) { return false; }
        properties.*member = static_cast<float>(number);
    }
    for (const auto& [name, member] : kMaterialColorFields) {
        if (value.contains(name) && !readOptionalColor(nlohmann::json{{"color", value[name]}},
                properties.*member, reason)) { return false; }
    }
    if (value.contains("baseColorFactor")) {
        const auto& color = value["baseColorFactor"];
        if (!color.is_array() || color.size() != 4u ||
            !std::all_of(color.begin(), color.end(), [](const auto& component) { return component.is_number(); })) {
            reason = "baseColorFactor must be a four-number array";
            return false;
        }
        properties.baseColorFactor = float4(color[0].get<float>(), color[1].get<float>(),
            color[2].get<float>(), color[3].get<float>());
    }
    if (value.contains("alphaMode")) {
        if (!value["alphaMode"].is_string()) { reason = "alphaMode must be a string"; return false; }
        properties.alphaMode = value["alphaMode"].get<std::string>();
    }
    if (value.contains("doubleSided")) {
        if (!value["doubleSided"].is_boolean()) { reason = "doubleSided must be a boolean"; return false; }
        properties.doubleSided = value["doubleSided"].get<bool>();
    }
    if (value.contains("decalReceiverMask")) {
        const auto& mask = value["decalReceiverMask"];
        if (!mask.is_number_unsigned() || mask.get<uint64_t>() > UINT32_MAX) {
            reason = "decalReceiverMask must be an unsigned 32-bit integer";
            return false;
        }
        properties.decalReceiverMask = mask.get<uint32_t>();
    }
    if (value.contains("toonSurfaceMask")) {
        const auto& mask = value["toonSurfaceMask"];
        if (!mask.is_number_unsigned() || mask.get<uint64_t>() > 255ull) {
            reason = "toonSurfaceMask must be an unsigned 8-bit integer [0, 255]";
            return false;
        }
        properties.toonSurfaceMask = mask.get<uint32_t>();
    }
    if (value.contains("unlit")) {
        if (!value["unlit"].is_boolean()) { reason = "unlit must be a boolean"; return false; }
        properties.unlit = value["unlit"].get<bool>();
    }
    if (!validMaterialProperties(properties)) { reason = "material factors are outside their supported range"; return false; }
    return true;
}

nlohmann::json serializeCameraProperties(const CameraProperties& properties)
{
    nlohmann::json value{
        {"type", cameraTypeDocumentName(properties.type)},
        {"znear", properties.znear},
        {"zfar", properties.zfar},
    };
    if (properties.type == CameraType::Perspective) {
        value["yfov"] = properties.yfov;
        value["aspectRatio"] = properties.aspectRatio;
    } else {
        value["xmag"] = properties.xmag;
        value["ymag"] = properties.ymag;
    }
    return value;
}

nlohmann::json serializeLightProperties(const LightProperties& properties)
{
    nlohmann::json value{
        {"type", properties.type},
        {"color", {properties.color.x, properties.color.y, properties.color.z}},
        {"intensity", properties.intensity},
        {"intensityUnit", lightUnitName(properties.intensityUnit)},
    };
    if (properties.type != "directional") {
        value["range"] = properties.range;
        value["sourceRadius"] = properties.sourceRadius;
        value["volumetricScatteringIntensity"] = properties.volumetricScatteringIntensity;
        value["castVolumetricShadow"] = properties.castVolumetricShadow;
    }
    if (properties.type == "spot") {
        value["innerConeAngle"] = properties.innerConeAngle;
        value["outerConeAngle"] = properties.outerConeAngle;
    }
    return value;
}

nlohmann::json serializeCelestialLight(const environment::CelestialLight& light)
{
    return {{"enabled", light.enabled}, {"direction", {light.direction.x, light.direction.y, light.direction.z}},
        {"color", {light.color.x, light.color.y, light.color.z}}, {"illuminance", light.illuminance},
        {"angularRadius", light.angularRadius}, {"castShadowsOnAtmosphere", light.castShadowsOnAtmosphere},
        {"irradianceMode", environment::celestialIrradianceModeName(light.irradianceMode)},
        {"topOfAtmosphereIrradiance", {light.topOfAtmosphereIrradiance.x,
            light.topOfAtmosphereIrradiance.y, light.topOfAtmosphereIrradiance.z}}};
}

bool readOptionalSpectrum(const nlohmann::json& value, const char* key, float3& destination, std::string& reason)
{
    if (!value.contains(key)) { return true; }
    if (!readOptionalColor(nlohmann::json{{"color", value[key]}}, destination, reason)) {
        reason = std::string(key) + " must be a finite three-number array";
        return false;
    }
    return true;
}

bool parseRectLight(const nlohmann::json& value, RectLight& light, std::string& reason)
{
    if (!value.is_object() || (value.contains("name") && !value["name"].is_string()) ||
        (value.contains("enabled") && !value["enabled"].is_boolean())) {
        reason = "rect light must be an object with an optional name and enabled flag";
        return false;
    }
    for (const auto& [key, field] : {std::pair{"width", &RectLight::width},
             {"height", &RectLight::height}, {"rollDegrees", &RectLight::rollDegrees},
             {"luminance", &RectLight::luminance}, {"range", &RectLight::range}}) {
        if (value.contains(key) && !value[key].is_number()) {
            reason = std::string(key) + " must be numeric";
            return false;
        }
        light.*field = value.value(key, light.*field);
    }
    light.name = value.value("name", light.name);
    light.enabled = value.value("enabled", light.enabled);
    return readOptionalColor(value, light.color, reason) &&
        readOptionalSpectrum(value, "position", light.position, reason) &&
        readOptionalSpectrum(value, "direction", light.direction, reason);
}

nlohmann::json serializeRectLight(const RectLight& light)
{
    return {{"name", light.name}, {"enabled", light.enabled},
        {"position", {light.position.x, light.position.y, light.position.z}},
        {"direction", {light.direction.x, light.direction.y, light.direction.z}},
        {"color", {light.color.x, light.color.y, light.color.z}}, {"width", light.width},
        {"height", light.height}, {"rollDegrees", light.rollDegrees},
        {"luminance", light.luminance}, {"range", light.range}};
}

bool parseCelestialLight(const nlohmann::json& value, environment::CelestialLight& light, std::string& reason)
{
    if (!value.is_object() || (value.contains("enabled") && !value["enabled"].is_boolean())) {
        reason = "celestial light must be an object with a boolean enabled field";
        return false;
    }
    if (value.contains("castShadowsOnAtmosphere") && !value["castShadowsOnAtmosphere"].is_boolean()) {
        reason = "castShadowsOnAtmosphere must be a boolean";
        return false;
    }
    if (value.contains("irradianceMode")) {
        if (!value["irradianceMode"].is_string() ||
            !environment::parseCelestialIrradianceMode(value["irradianceMode"].get<std::string>(), light.irradianceMode)) {
            reason = "irradianceMode must be spectral or photometric";
            return false;
        }
    }
    if (!readOptionalColor(value, light.color, reason) ||
        !readOptionalSpectrum(value, "direction", light.direction, reason) ||
        !readOptionalSpectrum(value, "topOfAtmosphereIrradiance", light.topOfAtmosphereIrradiance, reason)) {
        return false;
    }
    double illuminance = light.illuminance;
    double angularRadius = light.angularRadius;
    if (!readOptionalFiniteNumber(value, "illuminance", illuminance, reason) ||
        !readOptionalFiniteNumber(value, "angularRadius", angularRadius, reason)) {
        return false;
    }
    light.illuminance = static_cast<float>(illuminance);
    light.angularRadius = static_cast<float>(angularRadius);
    light.enabled = value.value("enabled", light.enabled);
    light.castShadowsOnAtmosphere = value.value("castShadowsOnAtmosphere", light.castShadowsOnAtmosphere);
    if (!environment::validCelestialLight(light)) {
        reason = "invalid celestial color, direction, lux, angular radius or TOA irradiance";
        return false;
    }
    return true;
}

nlohmann::json serializeAtmosphere(const environment::AtmosphereState& atmosphere)
{
    const auto spectrum = [](const float3& value) {
        return nlohmann::json::array({value.x, value.y, value.z});
    };
    return {{"planetCenter", atmosphere.planetCenter}, {"bottomRadiusKm", atmosphere.bottomRadiusKm},
        {"topRadiusKm", atmosphere.topRadiusKm}, {"rayleighScattering", spectrum(atmosphere.rayleighScattering)},
        {"rayleighScaleHeightKm", atmosphere.rayleighScaleHeightKm},
        {"mieScattering", spectrum(atmosphere.mieScattering)}, {"mieExtinction", spectrum(atmosphere.mieExtinction)},
        {"mieScaleHeightKm", atmosphere.mieScaleHeightKm}, {"mieAnisotropy", atmosphere.mieAnisotropy},
        {"ozoneAbsorption", spectrum(atmosphere.ozoneAbsorption)},
        {"ozoneCenterAltitudeKm", atmosphere.ozoneCenterAltitudeKm}, {"ozoneWidthKm", atmosphere.ozoneWidthKm},
        {"groundAlbedo", spectrum(atmosphere.groundAlbedo)}, {"maxAerialDistanceKm", atmosphere.maxAerialDistanceKm},
        {"aerialPerspectiveStartDepthKm", atmosphere.aerialPerspectiveStartDepthKm}};
}

bool parseAtmosphere(const nlohmann::json& value, environment::AtmosphereState& atmosphere, std::string& reason)
{
    if (!value.is_object()) {
        reason = "atmosphere must be an object";
        return false;
    }
    if (value.contains("planetCenter")) {
        const auto& center = value["planetCenter"];
        if (!center.is_array() || center.size() != 3u ||
            !std::ranges::all_of(center, [](const auto& component) { return component.is_number(); })) {
            reason = "planetCenter must be a finite three-number array in metres";
            return false;
        }
        for (size_t index = 0; index < atmosphere.planetCenter.size(); ++index) {
            atmosphere.planetCenter[index] = center[index].get<double>();
        }
    }
    const std::pair<const char*, float*> scalarFields[] = {
        {"bottomRadiusKm", &atmosphere.bottomRadiusKm}, {"topRadiusKm", &atmosphere.topRadiusKm},
        {"rayleighScaleHeightKm", &atmosphere.rayleighScaleHeightKm},
        {"mieScaleHeightKm", &atmosphere.mieScaleHeightKm}, {"mieAnisotropy", &atmosphere.mieAnisotropy},
        {"ozoneCenterAltitudeKm", &atmosphere.ozoneCenterAltitudeKm}, {"ozoneWidthKm", &atmosphere.ozoneWidthKm},
        {"maxAerialDistanceKm", &atmosphere.maxAerialDistanceKm},
        {"aerialPerspectiveStartDepthKm", &atmosphere.aerialPerspectiveStartDepthKm},
    };
    for (const auto& [key, destination] : scalarFields) {
        double number = *destination;
        if (!readOptionalFiniteNumber(value, key, number, reason)) { return false; }
        *destination = static_cast<float>(number);
    }
    for (const auto& [key, destination] : {
            std::pair{"rayleighScattering", &atmosphere.rayleighScattering},
            std::pair{"mieScattering", &atmosphere.mieScattering},
            std::pair{"mieExtinction", &atmosphere.mieExtinction},
            std::pair{"ozoneAbsorption", &atmosphere.ozoneAbsorption},
            std::pair{"groundAlbedo", &atmosphere.groundAlbedo}}) {
        if (!readOptionalSpectrum(value, key, *destination, reason)) { return false; }
    }
    if (!environment::validAtmosphereState(atmosphere)) {
        reason = "invalid atmosphere radius, center, coefficient, density, anisotropy, albedo or aerial perspective distance";
        return false;
    }
    return true;
}

using FogState = environment::VolumetricFogState;
using environment::LocalFogVolume;
constexpr std::pair<const char*, float FogState::*> kFogScalars[] = {
    {"density", &FogState::density}, {"heightFalloff", &FogState::heightFalloff}, {"heightMeters", &FogState::heightMeters},
    {"secondDensity", &FogState::secondDensity}, {"secondHeightFalloff", &FogState::secondHeightFalloff},
    {"secondHeightOffsetMeters", &FogState::secondHeightOffsetMeters}, {"extinctionScale", &FogState::extinctionScale},
    {"scatteringDistribution", &FogState::scatteringDistribution},
    {"directionalScatteringIntensity", &FogState::directionalScatteringIntensity},
    {"skyLightVolumetricScatteringIntensity", &FogState::skyLightVolumetricScatteringIntensity},
    {"skyOcclusionMaxDistanceMeters", &FogState::skyOcclusionMaxDistanceMeters},
    {"distanceMeters", &FogState::distanceMeters},
    {"startDistanceMeters", &FogState::startDistanceMeters}, {"nearFadeInDistanceMeters", &FogState::nearFadeInDistanceMeters},
};

constexpr std::pair<const char*, float LocalFogVolume::*> kLocalFogScalars[] = {
    {"radiusMeters", &LocalFogVolume::radiusMeters}, {"radialExtinction", &LocalFogVolume::radialExtinction},
    {"heightExtinction", &LocalFogVolume::heightExtinction}, {"heightFalloff", &LocalFogVolume::heightFalloff},
    {"heightOffset", &LocalFogVolume::heightOffset},
};

constexpr std::pair<const char*, std::array<float, 3> LocalFogVolume::*> kLocalFogVectors[] = {
    {"centerMeters", &LocalFogVolume::centerMeters}, {"rotationDegrees", &LocalFogVolume::rotationDegrees},
    {"albedo", &LocalFogVolume::albedo}, {"emissive", &LocalFogVolume::emissive},
};

nlohmann::json serializeVolumetricFog(const FogState& fog)
{
    nlohmann::json value = {{"enabled", fog.enabled}, {"albedo", {fog.albedo.x, fog.albedo.y, fog.albedo.z}},
        {"emissive", {fog.emissive.x, fog.emissive.y, fog.emissive.z}}};
    for (const auto& [name, field] : kFogScalars) {
        value[name] = fog.*field;
    }
    for (const auto& volume : fog.localVolumes) {
        nlohmann::json entry = {{"enabled", volume.enabled}, {"sortPriority", volume.sortPriority}};
        for (const auto& [name, field] : kLocalFogScalars) { entry[name] = volume.*field; }
        for (const auto& [name, field] : kLocalFogVectors) { entry[name] = volume.*field; }
        value["localVolumes"].push_back(std::move(entry));
    }
    return value;
}

bool parseLocalFogVolume(const nlohmann::json& value, LocalFogVolume& volume, std::string& reason)
{
    if (!value.is_object() || (value.contains("enabled") && !value["enabled"].is_boolean())) {
        reason = "local fog volume must be an object with an optional boolean enabled field";
        return false;
    }
    volume.enabled = value.value("enabled", true);
    if (const auto priority = value.find("sortPriority"); priority != value.end()) {
        if (!priority->is_number_integer() || priority->get<double>() < -127 || priority->get<double>() > 127) {
            reason = "sortPriority must be an integer from -127 to 127";
            return false;
        }
        volume.sortPriority = priority->get<int>();
    }
    for (const auto& [name, field] : kLocalFogScalars) {
        double number = volume.*field;
        if (!readOptionalFiniteNumber(value, name, number, reason)) { return false; }
        volume.*field = static_cast<float>(number);
    }
    for (const auto& [name, field] : kLocalFogVectors) {
        const auto vector = value.find(name);
        if (vector == value.end()) { continue; }
        if (!vector->is_array() || vector->size() != 3 ||
            !std::ranges::all_of(*vector, [](const auto& component) { return component.is_number(); })) {
            reason = std::string(name) + " must be a three-number array";
            return false;
        }
        volume.*field = vector->get<std::array<float, 3>>();
    }
    return true;
}

bool parseVolumetricFog(const nlohmann::json& value, FogState& fog, std::string& reason)
{
    if (!value.is_object() || (value.contains("enabled") && !value["enabled"].is_boolean())) {
        reason = "volumetricFog must be an object with a boolean enabled field";
        return false;
    }
    fog.enabled = value.value("enabled", fog.enabled);
    for (const auto& [name, field] : kFogScalars) {
        double number = fog.*field;
        if (!readOptionalFiniteNumber(value, name, number, reason)) { return false; }
        fog.*field = static_cast<float>(number);
    }
    if (!readOptionalSpectrum(value, "albedo", fog.albedo, reason) ||
        !readOptionalSpectrum(value, "emissive", fog.emissive, reason)) {
        return false;
    }
    if (const auto volumes = value.find("localVolumes"); volumes != value.end()) {
        if (!volumes->is_array()) { reason = "localVolumes must be an array"; return false; }
        fog.localVolumes.clear();
        for (const auto& entry : *volumes) {
            if (!parseLocalFogVolume(entry, fog.localVolumes.emplace_back(), reason)) { return false; }
        }
    }
    if (!environment::validVolumetricFog(fog)) {
        reason = "invalid fog layer, albedo, emission, scattering or view distance";
        return false;
    }
    return true;
}

nlohmann::json serializeEnvironmentTime(const environment::EnvironmentTimeState& time)
{
    return {{"julianDateUTC", time.julianDateUTC}, {"timeScale", time.timeScale}, {"paused", time.paused}};
}

bool parseEnvironmentTime(const nlohmann::json& value, environment::EnvironmentTimeState& time, std::string& reason)
{
    if (!value.is_object() || (value.contains("paused") && !value["paused"].is_boolean())) {
        reason = "time must be an object with a boolean paused field";
        return false;
    }
    if (!readOptionalFiniteNumber(value, "julianDateUTC", time.julianDateUTC, reason) ||
        !readOptionalFiniteNumber(value, "timeScale", time.timeScale, reason)) { return false; }
    time.paused = value.value("paused", time.paused);
    if (!environment::validEnvironmentTimeState(time)) {
        reason = "invalid UTC Julian date (1900-2100) or signed playback scale";
        return false;
    }
    return true;
}

nlohmann::json serializeAstronomy(const environment::AstronomyState& astronomy)
{
    const char* mode = astronomy.mode == environment::AstronomyMode::Astronomical ? "astronomical" :
        astronomy.mode == environment::AstronomyMode::SimplifiedDayCycle ? "simplifiedDayCycle" : "manual";
    return {{"mode", mode}, {"latitudeDegrees", astronomy.latitudeDegrees},
        {"longitudeDegrees", astronomy.longitudeDegrees}, {"moonAlbedo", astronomy.moonAlbedo}};
}

bool parseAstronomy(const nlohmann::json& value, environment::AstronomyState& astronomy, std::string& reason)
{
    if (!value.is_object()) { reason = "astronomy must be an object"; return false; }
    if (value.contains("mode")) {
        if (!value["mode"].is_string()) { reason = "astronomy.mode must be a string"; return false; }
        const auto mode = value["mode"].get<std::string>();
        if (mode == "manual") { astronomy.mode = environment::AstronomyMode::Manual; }
        else if (mode == "simplifiedDayCycle") { astronomy.mode = environment::AstronomyMode::SimplifiedDayCycle; }
        else if (mode == "astronomical") { astronomy.mode = environment::AstronomyMode::Astronomical; }
        else { reason = "astronomy.mode must be manual, simplifiedDayCycle or astronomical"; return false; }
    }
    double albedo = astronomy.moonAlbedo;
    if (!readOptionalFiniteNumber(value, "latitudeDegrees", astronomy.latitudeDegrees, reason) ||
        !readOptionalFiniteNumber(value, "longitudeDegrees", astronomy.longitudeDegrees, reason) ||
        !readOptionalFiniteNumber(value, "moonAlbedo", albedo, reason)) { return false; }
    astronomy.moonAlbedo = static_cast<float>(albedo);
    if (!environment::validAstronomyState(astronomy)) {
        reason = "invalid astronomy mode, observer latitude/longitude or lunar albedo";
        return false;
    }
    return true;
}

nlohmann::json serializeWeather(const environment::WeatherState& weather)
{
    nlohmann::json value{{"cloudEnabled", weather.cloudEnabled}, {"cloudCoverage", weather.cloudCoverage},
        {"cloudDensity", weather.cloudDensity}, {"cloudBaseAltitudeKm", weather.cloudBaseAltitudeKm},
        {"cloudTopAltitudeKm", weather.cloudTopAltitudeKm}, {"cloudExtinctionPerKm", weather.cloudExtinctionPerKm},
        {"cloudPatternWorldSizeKm", weather.cloudPatternWorldSizeKm}, {"cloudVerticalNoiseWorldSizeKm", weather.cloudVerticalNoiseWorldSizeKm},
        {"cloudDetailWorldSizeKm", weather.cloudDetailWorldSizeKm}, {"cloudDetailErosion", weather.cloudDetailErosion},
        {"cloudWarpStrength", weather.cloudWarpStrength}, {"cloudWarpDetailScale", weather.cloudWarpDetailScale},
        {"cloudPatternOffsetKm", {weather.cloudPatternOffsetKm.x, weather.cloudPatternOffsetKm.y}}, {"cloudShadowExtentKm", weather.cloudShadowExtentKm},
        {"aerosolDensity", weather.aerosolDensity}, {"humidity", weather.humidity},
        {"precipitation", weather.precipitation}, {"windSpeed", weather.windSpeed},
        {"windDirection", {weather.windDirection.x, weather.windDirection.y}}, {"noiseSeed", weather.noiseSeed}};
    if (weather.voxelCloud) {
        const auto& [minimum, maximum] = *weather.voxelCloud;
        value["voxelCloud"] = {{"minimumMetres", {minimum.x, minimum.y, minimum.z}},
            {"maximumMetres", {maximum.x, maximum.y, maximum.z}}};
    }
    if (weather.cloudShadingModel != environment::CloudShadingModel::Analytical) {
        value["cloudShadingModel"] = "Neural";
        value["cloudNeuralProfile"] = weather.cloudNeuralProfile;
    }
    return value;
}

bool parseWeather(const nlohmann::json& value, environment::WeatherState& weather, std::string& reason)
{
    if (!value.is_object() || (value.contains("cloudEnabled") && !value["cloudEnabled"].is_boolean())) {
        reason = "weather must be an object with a boolean cloudEnabled field";
        return false;
    }
    weather.cloudEnabled = value.value("cloudEnabled", weather.cloudEnabled);
    const std::pair<const char*, float*> scalars[] = {
        {"cloudCoverage", &weather.cloudCoverage}, {"cloudDensity", &weather.cloudDensity},
        {"cloudBaseAltitudeKm", &weather.cloudBaseAltitudeKm}, {"cloudTopAltitudeKm", &weather.cloudTopAltitudeKm},
        {"cloudPatternWorldSizeKm", &weather.cloudPatternWorldSizeKm}, {"cloudShadowExtentKm", &weather.cloudShadowExtentKm},
        {"cloudVerticalNoiseWorldSizeKm", &weather.cloudVerticalNoiseWorldSizeKm},
        {"cloudDetailWorldSizeKm", &weather.cloudDetailWorldSizeKm}, {"cloudDetailErosion", &weather.cloudDetailErosion},
        {"cloudWarpStrength", &weather.cloudWarpStrength}, {"cloudWarpDetailScale", &weather.cloudWarpDetailScale},
        {"cloudExtinctionPerKm", &weather.cloudExtinctionPerKm}, {"aerosolDensity", &weather.aerosolDensity},
        {"humidity", &weather.humidity}, {"precipitation", &weather.precipitation}, {"windSpeed", &weather.windSpeed},
    };
    for (const auto& [name, destination] : scalars) {
        double number = *destination;
        if (!readOptionalFiniteNumber(value, name, number, reason)) { return false; }
        *destination = static_cast<float>(number);
    }
    const std::pair<const char*, float2*> horizontalVectors[] = {
        {"windDirection", &weather.windDirection}, {"cloudPatternOffsetKm", &weather.cloudPatternOffsetKm},
    };
    for (const auto& [name, destination] : horizontalVectors) {
        const auto v = value.find(name);
        if (v == value.end()) { continue; }
        if (!v->is_array() || v->size() != 2 || !(*v)[0].is_number() || !(*v)[1].is_number()) {
            reason = std::string(name) + " must be a finite two-number array in horizontal ENU X/Z";
            return false;
        }
        *destination = float2((*v)[0].get<float>(), (*v)[1].get<float>());
    }
    if (value.contains("noiseSeed")) {
        const auto& seed = value["noiseSeed"];
        if (!seed.is_number_integer() || seed.get<double>() < 0.0 ||
            seed.get<double>() > double(std::numeric_limits<uint32_t>::max())) {
            reason = "noiseSeed must be an unsigned 32-bit integer";
            return false;
        }
        weather.noiseSeed = seed.get<uint32_t>();
    }
    if (value.contains("cloudShadingModel")) {
        if (!value["cloudShadingModel"].is_string()) {
            reason = "cloudShadingModel must be a string";
            return false;
        }
        const auto model = value["cloudShadingModel"].get<std::string>();
        if (model == "Analytical") {
            weather.cloudShadingModel = environment::CloudShadingModel::Analytical;
        } else if (model == "Neural") {
            weather.cloudShadingModel = environment::CloudShadingModel::Neural;
        } else {
            reason = "cloudShadingModel must be Analytical or Neural";
            return false;
        }
    }
    if (value.contains("cloudNeuralProfile")) {
        const auto& profile = value["cloudNeuralProfile"];
        if (!profile.is_number_integer() || profile.get<double>() < 0.0 || profile.get<double>() > 2.0) {
            reason = "cloudNeuralProfile must be an integer in [0, 2]";
            return false;
        }
        weather.cloudNeuralProfile = profile.get<uint32_t>();
    }
    if (const auto voxelCloud = value.find("voxelCloud"); voxelCloud != value.end()) {
        if (!voxelCloud->is_object() || !voxelCloud->contains("minimumMetres") ||
            !voxelCloud->contains("maximumMetres")) {
            reason = "voxelCloud requires minimumMetres and maximumMetres in world coordinates";
            return false;
        }
        environment::VoxelCloudBounds bounds;
        if (!readOptionalSpectrum(*voxelCloud, "minimumMetres", bounds.minimumMetres, reason) ||
            !readOptionalSpectrum(*voxelCloud, "maximumMetres", bounds.maximumMetres, reason)) {
            reason = "voxelCloud." + reason;
            return false;
        }
        weather.voxelCloud = bounds;
    }
    if (!environment::validWeatherState(weather)) {
        reason = "invalid cloud layer, voxel bounds, pattern scale or offset, detail size or erosion, shadow extent, coverage/density, aerosol/humidity, precipitation or wind";
        return false;
    }
    return true;
}

bool isSceneDocumentPath(const std::filesystem::path& path)
{
    auto filename = io::pathUtf8(path.filename());
    std::transform(filename.begin(), filename.end(), filename.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return filename.ends_with(kSceneDocumentSuffix);
}

void appendWarning(std::string& destination, std::string message)
{
    if (message.empty()) {
        return;
    }
    if (!destination.empty()) {
        destination += '\n';
    }
    destination += std::move(message);
}

std::filesystem::path normalizedPath(const std::filesystem::path& path)
{
    std::error_code error;
    std::filesystem::path normalized = std::filesystem::weakly_canonical(path, error);
    if (!error) {
        return normalized;
    }
    normalized = std::filesystem::absolute(path, error);
    return error ? path : normalized;
}

using IESProfileCache = std::map<std::filesystem::path, std::shared_ptr<const IESProfile>>;

bool parseIESLightSettings(const nlohmann::json& value, const std::filesystem::path& directory,
    IESProfileCache& profiles, PunctualLight& light, std::string& reason)
{
    const auto profile = value.find("iesProfile");
    if (profile == value.end()) {
        if (value.contains("iesRollDegrees") || value.contains("useIESIntensity")) {
            reason = "IES roll and intensity require iesProfile.";
            return false;
        }
        return true;
    }
    if (light.properties.type != "point" && light.properties.type != "spot") {
        reason = "IES profiles require a point or spot light.";
        return false;
    }
    if (!profile->is_string()) {
        reason = "iesProfile must be a file path string.";
        return false;
    }
    const auto& uri = profile->get_ref<const std::string&>();
    if (uri.empty() || uri.find('\0') != std::string::npos) {
        reason = "iesProfile must be a non-empty file path.";
        return false;
    }
    double roll = 0.0;
    if (!readOptionalFiniteNumber(value, "iesRollDegrees", roll, reason)) { return false; }
    if (std::abs(roll) > std::numeric_limits<float>::max()) {
        reason = "iesRollDegrees is outside the supported range.";
        return false;
    }
    if (value.contains("useIESIntensity") && !value["useIESIntensity"].is_boolean()) {
        reason = "useIESIntensity must be a boolean.";
        return false;
    }
    const auto path = normalizedPath(directory / io::pathFromUtf8(uri));
    auto& loaded = profiles[path];
    if (!loaded) {
        loaded = loadIESProfile(path, reason);
        if (!loaded) {
            reason = "iesProfile '" + uri + "': " + reason;
            return false;
        }
    }
    light.iesProfile = loaded;
    light.iesRollDegrees = static_cast<float>(roll);
    light.useIESIntensity = value.value("useIESIntensity", false);
    return true;
}

std::optional<RealtimeGISettings> parseRealtimeGI(const nlohmann::json& value,
    const std::filesystem::path& documentDirectory, std::string& error)
{
    if (!value.is_object()) {
        error = "world.realtimeGI must be an object.";
        return std::nullopt;
    }

    RealtimeGISettings settings;
    const auto readPaths = [&](const char* key, std::vector<std::filesystem::path>& paths, bool required) {
        const auto entries = value.find(key);
        if (entries == value.end() && !required) { return true; }
        if (entries == value.end() || !entries->is_array() || (required && entries->empty()) ||
            !std::ranges::all_of(*entries, [](const nlohmann::json& entry) {
                return entry.is_string() && !entry.get_ref<const std::string&>().empty();
            })) {
            error = std::string("Invalid world.realtimeGI.") + key + " path array.";
            return false;
        }
        paths.reserve(entries->size());
        for (const auto& entry : *entries) {
            paths.push_back(normalizedPath(documentDirectory / io::pathFromUtf8(entry.get_ref<const std::string&>())));
        }
        return true;
    };
    if (!readPaths("distanceFieldPaths", settings.distanceFieldPaths, true) ||
        !readPaths("meshCardPaths", settings.meshCardPaths, true) ||
        !readPaths("detailDistanceFieldPaths", settings.detailDistanceFieldPaths, false)) {
        return std::nullopt;
    }

    if (const auto center = value.find("center"); center != value.end()) {
        if (!center->is_array() || center->size() != 3u ||
            !std::ranges::all_of(*center, [](const nlohmann::json& component) {
                return component.is_number() && std::isfinite(component.get<double>());
            })) {
            error = "world.realtimeGI.center must be a finite three-number array.";
            return std::nullopt;
        }
        settings.center = center->get<std::array<double, 3>>();
    }
    if (const auto extent = value.find("extent"); extent != value.end()) {
        const float meters = extent->is_number() ? extent->get<float>() : 0.0f;
        if (!std::isfinite(meters) || meters <= 0.0f) {
            error = "world.realtimeGI.extent must be a finite positive number.";
            return std::nullopt;
        }
        settings.extent = meters;
    }
    if (const auto clipmapCount = value.find("clipmapCount"); clipmapCount != value.end()) {
        const uint64_t count = clipmapCount->is_number_integer() ? clipmapCount->get<uint64_t>() : 0u;
        if (count < 1 || count > 6) {
            error = "world.realtimeGI.clipmapCount must be an integer from 1 to 6.";
            return std::nullopt;
        }
        settings.clipmapCount = static_cast<uint32_t>(count);
    }
    return settings;
}

nlohmann::json serializeRealtimeGI(const RealtimeGISettings& settings, const std::filesystem::path& documentDirectory)
{
    const auto serializePaths = [&](const std::vector<std::filesystem::path>& paths) {
        auto value = nlohmann::json::array();
        for (const auto& path : paths) {
            std::error_code error;
            const auto relative = std::filesystem::relative(path, documentDirectory, error);
            value.push_back(io::pathUtf8(error || relative.empty() ? path : relative));
        }
        return value;
    };
    nlohmann::json value{{"distanceFieldPaths", serializePaths(settings.distanceFieldPaths)},
        {"meshCardPaths", serializePaths(settings.meshCardPaths)}};
    if (!settings.detailDistanceFieldPaths.empty()) {
        value["detailDistanceFieldPaths"] = serializePaths(settings.detailDistanceFieldPaths);
    }
    if (settings.center) { value["center"] = *settings.center; }
    if (settings.extent) { value["extent"] = *settings.extent; }
    if (settings.clipmapCount) { value["clipmapCount"] = *settings.clipmapCount; }
    return value;
}

bool parseSceneDocumentHeader(const std::filesystem::path& path, const std::string& contents,
    nlohmann::json& document, int& version, std::string& error)
{
    try {
        document = nlohmann::json::parse(contents);
    } catch (const std::exception& exception) {
        error = "Failed to parse scene document: " + std::string(exception.what());
        return false;
    }
    if (!document.contains("version") || !document["version"].is_number_integer()) {
        error = "Scene document has no integer version field.";
        return false;
    }
    version = document.value("version", 0);
    if (version < kOldestSceneDocumentVersion || version > kSceneDocumentVersion) {
        error = "Unsupported scene document version in " + io::pathUtf8(path);
        return false;
    }
    return true;
}

bool readSingleSceneSource(const nlohmann::json& document, const std::filesystem::path& path,
    std::filesystem::path& sourcePath, std::string& error)
{
    const auto source = document.find("source");
    if (source == document.end() || !source->is_string()) {
        error = "Scene document has no string source field.";
        return false;
    }
    sourcePath = io::pathFromUtf8(source->get_ref<const std::string&>());
    if (sourcePath.is_relative()) { sourcePath = path.parent_path() / sourcePath; }
    return true;
}

bool readMatrix(
    const nlohmann::json& value,
    float4x4& matrix,
    std::string& reason)
{
    if (!value.is_array() || value.size() != 16u) {
        reason = "matrix must be a 16-number array";
        return false;
    }
    for (size_t index = 0; index < 16u; ++index) {
        if (!value[index].is_number()) {
            reason = "matrix must be a 16-number array";
            return false;
        }
        matrix.a[index] = value[index].get<float>();
        if (!std::isfinite(matrix.a[index])) {
            reason = "matrix must be finite";
            return false;
        }
    }
    return true;
}

nlohmann::json serializeMatrix(const float4x4& matrix)
{
    nlohmann::json value = nlohmann::json::array();
    for (const float component : matrix.a) {
        value.push_back(component);
    }
    return value;
}

template<typename T>
bool readInteger(const nlohmann::json& value, T& result)
{
    if (!value.is_number_integer()) { return false; }
    if (value.is_number_unsigned()) {
        const auto number = value.get<uint64_t>();
        if (!std::in_range<T>(number)) { return false; }
        result = static_cast<T>(number);
    } else {
        const auto number = value.get<int64_t>();
        if (!std::in_range<T>(number)) { return false; }
        result = static_cast<T>(number);
    }
    return true;
}

bool readPrimitiveOverride(const nlohmann::json& value, bool legacyOffset,
    int32_t& primitiveIndex, float4x4& localTransform)
{
    if (!value.is_object() || !value.contains("primitiveIndex") ||
        !readInteger(value["primitiveIndex"], primitiveIndex) || primitiveIndex < 0 ||
        !value.contains("primitiveName") || !value["primitiveName"].is_string()) {
        return false;
    }
    if (!legacyOffset) {
        const auto matrix = value.find("localMatrix");
        std::string reason;
        return matrix != value.end() && readMatrix(*matrix, localTransform, reason);
    }
    const auto offset = value.find("offset");
    if (offset == value.end() || !offset->is_array() || offset->size() != 3 ||
        !std::ranges::all_of(*offset, [](const auto& component) { return component.is_number(); })) {
        return false;
    }
    const auto components = offset->get<std::array<float, 3>>();
    localTransform.SetupByTranslation(float3(components[0], components[1], components[2]));
    return true;
}

bool loadDecals(Scene& scene, const nlohmann::json& values, const std::filesystem::path& directory,
    std::string& reason)
{
    if (!values.is_array()) { reason = "world.decals must be an array."; return false; }
    std::unordered_set<uint32_t> ids;
    for (const auto& value : values) {
        RenderDecal decal;
        if (!value.is_object() || !value.contains("id") || !readInteger(value["id"], decal.id) ||
            !ids.insert(decal.id).second) {
            reason = "Each world.decals entry requires a unique uint32 id.";
            return false;
        }
        reason = "Invalid world.decals entry " + std::to_string(decal.id) + ".";
        if ((value.contains("priority") && !readInteger(value["priority"], decal.priority)) ||
            (value.contains("receiverMask") && !readInteger(value["receiverMask"], decal.receiverMask)) ||
            (value.contains("enabled") && !value["enabled"].is_boolean())) { return false; }
        decal.enabled = value.value("enabled", true);
        if (value.contains("worldFromDecal") && !readMatrix(value["worldFromDecal"], decal.worldFromDecal, reason)) {
            return false;
        }
        if (value.contains("baseColor")) {
            const auto& color = value["baseColor"];
            if (!color.is_array() || color.size() != 4) { return false; }
            for (size_t i = 0; i < 4; ++i) {
                if (!color[i].is_number()) { return false; }
                decal.baseColor.a[i] = color[i].get<float>();
            }
        }
        for (const auto& [key, field] : {std::pair{"roughness", &decal.roughness},
                 {"roughnessOpacity", &decal.roughnessOpacity}}) {
            if (value.contains(key)) {
                if (!value[key].is_number()) { return false; }
                *field = value[key].get<float>();
            }
        }
        const auto readTexture = [&](const char* key, int32_t& index, std::filesystem::path& file) {
            if (!value.contains(key)) { return true; }
            const auto& binding = value[key];
            if (!binding.is_string()) { return readInteger(binding, index); }
            const auto asset = io::pathFromUtf8(binding.get_ref<const std::string&>());
            if (asset.empty()) { return false; }
            file = directory / asset;
            return true;
        };
        std::filesystem::path baseColorFile, roughnessFile;
        if (!readTexture("baseColorTexture", decal.baseColorTexture, baseColorFile) ||
            !readTexture("roughnessTexture", decal.roughnessTexture, roughnessFile) ||
            !scene.setDecal(decal, baseColorFile, roughnessFile)) { return false; }
    }
    reason.clear();
    return true;
}

nlohmann::json serializeDecals(const Scene& scene, const std::filesystem::path& directory)
{
    auto values = nlohmann::json::array();
    for (const auto& decal : scene.decals()) {
        nlohmann::json value = {{"id", decal.id}, {"priority", decal.priority}, {"enabled", decal.enabled},
            {"worldFromDecal", serializeMatrix(decal.worldFromDecal)}, {"receiverMask", decal.receiverMask},
            {"baseColor", {decal.baseColor.x, decal.baseColor.y, decal.baseColor.z, decal.baseColor.w}},
            {"roughness", decal.roughness}, {"roughnessOpacity", decal.roughnessOpacity}};
        const auto writeTexture = [&](const char* key, int32_t index) {
            if (index < 0) { return; }
            const auto image = scene.textures()[index].imageIndex;
            const auto file = io::pathFromUtf8(scene.images()[image].uri);
            if (file.is_absolute()) {
                std::error_code error;
                const auto relative = std::filesystem::relative(file, directory, error);
                value[key] = io::pathUtf8(error || relative.empty() ? file : relative);
            } else {
                value[key] = index;
            }
        };
        writeTexture("baseColorTexture", decal.baseColorTexture);
        writeTexture("roughnessTexture", decal.roughnessTexture);
        values.push_back(std::move(value));
    }
    return values;
}

bool loadShellFurs(Scene& scene, const nlohmann::json& values, const std::filesystem::path& directory, std::string& reason)
{
    if (!values.is_array()) { reason = "world.shellFurs must be an array."; return false; }
    auto readPath = [&directory](const nlohmann::json& obj, const char* key, std::filesystem::path& dst) -> bool {
        if (!obj.contains(key)) { return true; }
        if (!obj[key].is_string()) { return false; }
        const std::string text = obj[key].get<std::string>();
        if (text.empty()) {
            dst.clear();
            return true;
        }
        auto rawPath = io::pathFromUtf8(text);
        if (rawPath.is_relative()) {
            std::error_code ec;
            const auto docRelative = (directory / rawPath).lexically_normal();
            if (std::filesystem::exists(docRelative, ec)) {
                rawPath = docRelative;
            } else {
                const auto projRelative = (std::filesystem::path(PROJECT_SOURCE_DIR) / rawPath).lexically_normal();
                rawPath = std::filesystem::exists(projRelative, ec) ? projRelative : docRelative;
            }
        }
        dst = std::move(rawPath);
        return true;
    };
    auto readVec3 = [](const nlohmann::json& obj, const char* key, float3& dst) -> bool {
        if (!obj.contains(key)) { return true; }
        const auto& v = obj[key];
        if (!v.is_array() || v.size() != 3 || !v[0].is_number() || !v[1].is_number() || !v[2].is_number()) {
            return false;
        }
        dst = float3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
        return true;
    };
    auto readFloat = [](const nlohmann::json& obj, const char* key, float& dst) -> bool {
        if (!obj.contains(key)) { return true; }
        if (!obj[key].is_number()) { return false; }
        dst = obj[key].get<float>();
        return true;
    };
    std::unordered_set<uint32_t> ids;
    for (const auto& value : values) {
        ShellFurInstance fur;
        if (!value.is_object() || !value.contains("id") || !readInteger(value["id"], fur.id) ||
            fur.id == 0u || !ids.insert(fur.id).second) {
            reason = "Each world.shellFurs entry requires a unique non-zero uint32 id.";
            return false;
        }
        reason = "Invalid world.shellFurs entry " + std::to_string(fur.id) + ".";
        if (value.contains("name")) {
            if (!value["name"].is_string()) { return false; }
            fur.name = value["name"].get<std::string>();
        }
        if (value.contains("attachedRenderNode") && !readInteger(value["attachedRenderNode"], fur.attachedRenderNode)) {
            return false;
        }
        if (value.contains("renderMode")) {
            if (!value["renderMode"].is_string()) { return false; }
            const auto mode = value["renderMode"].get<std::string>();
            if (mode == "deferredStochastic") { fur.renderMode = ShellFurRenderMode::DeferredStochastic; }
            else if (mode == "forwardAlphaBlend") { fur.renderMode = ShellFurRenderMode::ForwardAlphaBlend; }
            else { return false; }
        }
        if (value.contains("shadingModel")) {
            if (!value["shadingModel"].is_string()) { return false; }
            const auto model = value["shadingModel"].get<std::string>();
            if (model == "kajiyaKayFuzz") { fur.shadingModel = ShellFurShadingModel::KajiyaKayFuzz; }
            else if (model == "rtxcrFarField") { fur.shadingModel = ShellFurShadingModel::RTXCRFarField; }
            else { return false; }
        }
        if (value.contains("shellCount") && !readInteger(value["shellCount"], fur.shellCount)) {
            return false;
        }
        if (!readFloat(value, "furLength", fur.furLength) ||
            !readFloat(value, "shellDistributionPower", fur.shellDistributionPower) ||
            !readFloat(value, "strandDensity", fur.strandDensity) ||
            !readFloat(value, "strandRadius", fur.strandRadius) ||
            !readFloat(value, "taperPower", fur.taperPower) ||
            !readFloat(value, "clumpScale", fur.clumpScale) ||
            !readFloat(value, "clumpStrength", fur.clumpStrength) ||
            !readFloat(value, "curlAmplitude", fur.curlAmplitude) ||
            !readFloat(value, "curlFrequency", fur.curlFrequency) ||
            !readFloat(value, "combStrength", fur.combStrength) ||
            !readVec3(value, "combDirection", fur.combDirection) ||
            !readVec3(value, "gravity", fur.gravity) ||
            !readFloat(value, "windStrength", fur.windStrength) ||
            !readFloat(value, "windFrequency", fur.windFrequency) ||
            !readVec3(value, "rootColor", fur.rootColor) ||
            !readVec3(value, "tipColor", fur.tipColor) ||
            !readFloat(value, "colorCurve", fur.colorCurve) ||
            !readFloat(value, "colorVariation", fur.colorVariation) ||
            !readFloat(value, "roughness", fur.roughness) ||
            !readFloat(value, "azimuthalRoughness", fur.azimuthalRoughness) ||
            !readFloat(value, "aoRoot", fur.aoRoot) ||
            !readFloat(value, "aoPower", fur.aoPower) ||
            !readFloat(value, "selfShadowDensity", fur.selfShadowDensity) ||
            !readFloat(value, "backscatterStrength", fur.backscatterStrength) ||
            !readFloat(value, "microParallaxSteps", fur.microParallaxSteps) ||
            !readFloat(value, "colorMapStrength", fur.colorMapStrength) ||
            !readVec3(value, "windDirection", fur.windDirection) ||
            !readFloat(value, "windTurbulence", fur.windTurbulence) ||
            !readFloat(value, "stiffness", fur.stiffness) ||
            !readFloat(value, "damping", fur.damping) ||
            !readFloat(value, "inertiaScale", fur.inertiaScale) ||
            !readFloat(value, "maxDisplacement", fur.maxDisplacement) ||
            !readFloat(value, "finGrazingThreshold", fur.finGrazingThreshold) ||
            !readFloat(value, "finOpacity", fur.finOpacity) ||
            !readFloat(value, "lodFullScreenPixels", fur.lodFullScreenPixels) ||
            !readFloat(value, "lodCullScreenPixels", fur.lodCullScreenPixels) ||
            !readFloat(value, "proxyMaxError", fur.proxyMaxError) ||
            !readFloat(value, "guardHairStrength", fur.guardHairStrength) ||
            !readFloat(value, "guardHairDensityRatio", fur.guardHairDensityRatio) ||
            !readFloat(value, "guardHairTipBoost", fur.guardHairTipBoost) ||
            !readFloat(value, "uvFilterStrength", fur.uvFilterStrength) ||
            !readPath(value, "lengthDensityMap", fur.lengthDensityMap) ||
            !readPath(value, "combFlowMap", fur.combFlowMap) ||
            !readPath(value, "colorTintMap", fur.colorTintMap)) {
            return false;
        }
        if (value.contains("enableProxySimplification")) {
            if (!value["enableProxySimplification"].is_boolean()) { return false; }
            fur.enableProxySimplification = value["enableProxySimplification"].get<bool>();
        }
        if (value.contains("proxyTargetTriangles") && !readInteger(value["proxyTargetTriangles"], fur.proxyTargetTriangles)) {
            return false;
        }
        if (value.contains("enableFins")) {
            if (!value["enableFins"].is_boolean()) { return false; }
            fur.enableFins = value["enableFins"].get<bool>();
        }
        if (value.contains("visible")) {
            if (!value["visible"].is_boolean()) { return false; }
            fur.visible = value["visible"].get<bool>();
        }
        if (!scene.setShellFurInstance(std::move(fur))) { return false; }
    }
    reason.clear();
    return true;
}

nlohmann::json serializeShellFurs(const Scene& scene, const std::filesystem::path& directory)
{
    auto values = nlohmann::json::array();
    auto vec3Json = [](const float3& v) { return nlohmann::json::array({v.x, v.y, v.z}); };
    auto pathString = [&directory](const std::filesystem::path& p) -> std::string {
        if (p.empty()) { return {}; }
        std::filesystem::path serialized = p;
        if (serialized.is_absolute()) {
            std::error_code error;
            const auto relative = std::filesystem::relative(serialized, directory, error);
            if (!error && !relative.empty()) {
                serialized = relative;
            }
        }
        return io::pathUtf8(serialized);
    };
    for (const auto& fur : scene.shellFurInstances()) {
        nlohmann::json value = {
            {"id", fur.id},
            {"attachedRenderNode", fur.attachedRenderNode},
            {"renderMode", fur.renderMode == ShellFurRenderMode::ForwardAlphaBlend ? "forwardAlphaBlend" : "deferredStochastic"},
            {"shadingModel", fur.shadingModel == ShellFurShadingModel::KajiyaKayFuzz ? "kajiyaKayFuzz" : "rtxcrFarField"},
            {"shellCount", fur.shellCount},
            {"furLength", fur.furLength},
            {"shellDistributionPower", fur.shellDistributionPower},
            {"strandDensity", fur.strandDensity},
            {"strandRadius", fur.strandRadius},
            {"taperPower", fur.taperPower},
            {"clumpScale", fur.clumpScale},
            {"clumpStrength", fur.clumpStrength},
            {"curlAmplitude", fur.curlAmplitude},
            {"curlFrequency", fur.curlFrequency},
            {"combStrength", fur.combStrength},
            {"combDirection", vec3Json(fur.combDirection)},
            {"gravity", vec3Json(fur.gravity)},
            {"windStrength", fur.windStrength},
            {"windFrequency", fur.windFrequency},
            {"rootColor", vec3Json(fur.rootColor)},
            {"tipColor", vec3Json(fur.tipColor)},
            {"colorCurve", fur.colorCurve},
            {"colorVariation", fur.colorVariation},
            {"roughness", fur.roughness},
            {"azimuthalRoughness", fur.azimuthalRoughness},
            {"aoRoot", fur.aoRoot},
            {"aoPower", fur.aoPower},
            {"selfShadowDensity", fur.selfShadowDensity},
            {"backscatterStrength", fur.backscatterStrength},
            {"microParallaxSteps", fur.microParallaxSteps},
            {"colorMapStrength", fur.colorMapStrength},
            {"windDirection", vec3Json(fur.windDirection)},
            {"windTurbulence", fur.windTurbulence},
            {"stiffness", fur.stiffness},
            {"damping", fur.damping},
            {"inertiaScale", fur.inertiaScale},
            {"maxDisplacement", fur.maxDisplacement},
            {"enableFins", fur.enableFins},
            {"finGrazingThreshold", fur.finGrazingThreshold},
            {"finOpacity", fur.finOpacity},
            {"lodFullScreenPixels", fur.lodFullScreenPixels},
            {"lodCullScreenPixels", fur.lodCullScreenPixels},
            {"enableProxySimplification", fur.enableProxySimplification},
            {"proxyTargetTriangles", fur.proxyTargetTriangles},
            {"proxyMaxError", fur.proxyMaxError},
            {"guardHairStrength", fur.guardHairStrength},
            {"guardHairDensityRatio", fur.guardHairDensityRatio},
            {"guardHairTipBoost", fur.guardHairTipBoost},
            {"uvFilterStrength", fur.uvFilterStrength},
            {"visible", fur.visible},
        };
        if (!fur.name.empty()) { value["name"] = fur.name; }
        if (!fur.lengthDensityMap.empty()) { value["lengthDensityMap"] = pathString(fur.lengthDensityMap); }
        if (!fur.combFlowMap.empty()) { value["combFlowMap"] = pathString(fur.combFlowMap); }
        if (!fur.colorTintMap.empty()) { value["colorTintMap"] = pathString(fur.colorTintMap); }
        values.push_back(std::move(value));
    }
    return values;
}

bool loadGrooms(Scene& scene, const nlohmann::json& values, const std::filesystem::path& directory,
    std::string& reason)
{
    if (!values.is_array()) { reason = "world.grooms must be an array."; return false; }
    std::unordered_set<uint32_t> ids;
    for (const auto& value : values) {
        GroomInstance groom;
        if (!value.is_object() || !value.contains("id") || !readInteger(value["id"], groom.id) ||
            groom.id == 0u || !ids.insert(groom.id).second) {
            reason = "Each world.grooms entry requires a unique non-zero uint32 id.";
            return false;
        }
        reason = "Invalid world.grooms entry " + std::to_string(groom.id) + ".";
        if (!value.contains("assetPath") || !value["assetPath"].is_string() ||
            value["assetPath"].get_ref<const std::string&>().empty()) {
            return false;
        }
        auto rawPath = io::pathFromUtf8(value["assetPath"].get_ref<const std::string&>());
        if (rawPath.is_relative()) {
            std::error_code ec;
            const auto docRelative = (directory / rawPath).lexically_normal();
            if (std::filesystem::exists(docRelative, ec)) {
                rawPath = docRelative;
            } else {
                const auto projRelative = (std::filesystem::path(PROJECT_SOURCE_DIR) / rawPath).lexically_normal();
                rawPath = std::filesystem::exists(projRelative, ec) ? projRelative : docRelative;
            }
        }
        groom.assetPath = rawPath;
        if (value.contains("name")) {
            if (!value["name"].is_string()) { return false; }
            groom.name = value["name"].get<std::string>();
        }
        if (value.contains("localTransform") && !readMatrix(value["localTransform"], groom.localTransform, reason)) {
            return false;
        }
        if (value.contains("attachedRenderNode") && !readInteger(value["attachedRenderNode"], groom.attachedRenderNode)) {
            return false;
        }
        if (value.contains("materialOverrides")) {
            if (!value["materialOverrides"].is_array()) { return false; }
            for (const auto& uri : value["materialOverrides"]) {
                if (!uri.is_string()) { return false; }
                groom.materialOverrides.push_back(uri.get<std::string>());
            }
        }
        if (value.contains("lodBias")) {
            if (!value["lodBias"].is_number()) { return false; }
            groom.lodBias = value["lodBias"].get<float>();
        }
        if (value.contains("densityScale")) {
            if (!value["densityScale"].is_number()) { return false; }
            groom.densityScale = value["densityScale"].get<float>();
        }
        if (value.contains("visible")) {
            if (!value["visible"].is_boolean()) { return false; }
            groom.visible = value["visible"].get<bool>();
        }
        if (!scene.setGroomInstance(std::move(groom))) { return false; }
    }
    reason.clear();
    return true;
}

nlohmann::json serializeGrooms(const Scene& scene, const std::filesystem::path& directory)
{
    auto values = nlohmann::json::array();
    for (const auto& groom : scene.groomInstances()) {
        std::filesystem::path serializedPath = groom.assetPath;
        if (serializedPath.is_absolute()) {
            std::error_code error;
            const auto relative = std::filesystem::relative(serializedPath, directory, error);
            if (!error && !relative.empty()) {
                serializedPath = relative;
            }
        }
        nlohmann::json value = {
            {"id", groom.id},
            {"assetPath", io::pathUtf8(serializedPath)},
            {"localTransform", serializeMatrix(groom.localTransform)},
            {"attachedRenderNode", groom.attachedRenderNode},
            {"lodBias", groom.lodBias},
            {"densityScale", groom.densityScale},
            {"visible", groom.visible},
        };
        if (!groom.name.empty()) { value["name"] = groom.name; }
        if (!groom.materialOverrides.empty()) { value["materialOverrides"] = groom.materialOverrides; }
        values.push_back(std::move(value));
    }
    return values;
}

bool parseCompositeSources(
    const nlohmann::json& document,
    const std::filesystem::path& documentPath,
    std::vector<SceneSourceDesc>& sources,
    std::string& error)
{
    if (!document.contains("sources") || !document["sources"].is_array() ||
        document["sources"].empty()) {
        error = "Scene document sources must be a non-empty array.";
        return false;
    }

    std::unordered_set<std::string> sourceIds;
    sources.clear();
    sources.reserve(document["sources"].size());
    for (size_t sourceIndex = 0; sourceIndex < document["sources"].size(); ++sourceIndex) {
        const nlohmann::json& value = document["sources"][sourceIndex];
        const std::string prefix = "Scene source " + std::to_string(sourceIndex) + ' ';
        if (!value.is_object()) {
            error = prefix + "must be an object.";
            return false;
        }
        if (!value.contains("id") || !value["id"].is_string() ||
            value["id"].get_ref<const std::string&>().empty()) {
            error = prefix + "has no non-empty string id.";
            return false;
        }
        if (!value.contains("path") || !value["path"].is_string() ||
            value["path"].get_ref<const std::string&>().empty()) {
            error = prefix + "has no non-empty string path.";
            return false;
        }
        if (value.contains("enabled") && !value["enabled"].is_boolean()) {
            error = prefix + "enabled must be a boolean.";
            return false;
        }

        SceneSourceDesc source;
        source.id = value["id"].get<std::string>();
        if (!sourceIds.emplace(source.id).second) {
            error = "Scene document contains duplicate source id '" + source.id + "'.";
            return false;
        }
        source.path = io::pathFromUtf8(value["path"].get_ref<const std::string&>());
        if (source.path.is_relative()) {
            source.path = documentPath.parent_path() / source.path;
        }
        source.path = normalizedPath(source.path);
        source.mountMatrix = float4x4::Identity();
        if (value.contains("mountMatrix")) {
            std::string reason;
            if (!readMatrix(value["mountMatrix"], source.mountMatrix, reason)) {
                error = prefix + "mountMatrix is invalid: " + reason + '.';
                return false;
            }
        }
        source.enabled = value.value("enabled", true);
        sources.push_back(std::move(source));
    }
    return true;
}

bool sameImportedSource(const ImportedLightBinding& a, const ImportedLightBinding& b)
{
    return a.sourceId == b.sourceId && a.sourceNodeIndex == b.sourceNodeIndex;
}

bool compatibleImportedProperties(const LightProperties& current, const LightProperties& next)
{
    // Match the source component's editable fields before publishing a batch.
    return current.type == next.type &&
        (current.type == "point" || current.type == "spot") &&
        (current.type == "spot" || (current.innerConeAngle == next.innerConeAngle &&
            current.outerConeAngle == next.outerConeAngle));
}

const RenderLight* importedLightSource(const Scene& scene, const ImportedLightBinding& binding)
{
    const auto object = scene.objectForSourceNode(binding.sourceId, binding.sourceNodeIndex);
    const auto* component = object.tryGetComponent<LightComponent>();
    if (component == nullptr || component->renderLightIndex < 0 ||
        static_cast<size_t>(component->renderLightIndex) >= scene.lights().size()) { return nullptr; }
    const auto& light = scene.lights()[static_cast<size_t>(component->renderLightIndex)];
    return light.object == object.entity() ? &light : nullptr;
}

float3 lightVector(const float4x4& matrix, const float3& value)
{
    return float3(matrix.a00 * value.x + matrix.a01 * value.y + matrix.a02 * value.z,
        matrix.a10 * value.x + matrix.a11 * value.y + matrix.a12 * value.z,
        matrix.a20 * value.x + matrix.a21 * value.y + matrix.a22 * value.z);
}

float3 lightPosition(const float4x4& matrix, const float3& value)
{
    return lightVector(matrix, value) + float3(matrix.a03, matrix.a13, matrix.a23);
}

float3 lightDirection(const float3& value)
{
    const double lengthSquared = double(value.x) * value.x + double(value.y) * value.y + double(value.z) * value.z;
    return std::isfinite(lengthSquared) && lengthSquared > 1e-12
        ? value * static_cast<float>(1.0 / std::sqrt(lengthSquared)) : float3(0.0f, 0.0f, -1.0f);
}

bool sameLightVector(const float3& a, const float3& b)
{
    return std::abs(a.x - b.x) < 1e-6f && std::abs(a.y - b.y) < 1e-6f && std::abs(a.z - b.z) < 1e-6f;
}

bool parseImportedSource(const nlohmann::json& value, ImportedLightBinding& binding)
{
    if (!value.is_object() || !value.contains("sourceId") || !value["sourceId"].is_string() ||
        value["sourceId"].get_ref<const std::string&>().empty() ||
        !value.contains("nodeIndex") || !value["nodeIndex"].is_number_integer()) { return false; }
    const auto index = value["nodeIndex"].get<int64_t>();
    if (index < 0 || index > INT32_MAX) { return false; }
    binding.sourceId = value["sourceId"].get<std::string>();
    binding.sourceNodeIndex = static_cast<int32_t>(index);
    std::string reason;
    for (const char* key : {"localPosition", "localDirection"}) {
        if (value.contains(key) && !readOptionalColor(nlohmann::json{{"color", value[key]}},
            std::string_view(key) == "localPosition" ? binding.localPosition : binding.localDirection, reason)) {
            return false;
        }
    }
    return true;
}

nlohmann::json serializeImportedSource(const ImportedLightBinding& binding, bool includePose)
{
    nlohmann::json value{{"sourceId", binding.sourceId}, {"nodeIndex", binding.sourceNodeIndex}};
    if (includePose) {
        value["localPosition"] = {binding.localPosition.x, binding.localPosition.y, binding.localPosition.z};
        value["localDirection"] = {binding.localDirection.x, binding.localDirection.y, binding.localDirection.z};
    }
    return value;
}

} // namespace

std::filesystem::path SceneDocument::sidecarPathForSource(
    const std::filesystem::path& sourcePath)
{
    auto path = sourcePath;
    path.replace_extension(kSceneDocumentSuffix);
    return path;
}

SceneDocument::StreamGeometrySource SceneDocument::streamGeometrySource(const std::filesystem::path& path)
{
    const auto isExternalGltf = [](const std::filesystem::path& candidate) {
        std::string ext = candidate.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return ext == ".gltf";
    };
    if (!isSceneDocumentPath(path)) {
        return {.path = path, .requiresSourceTriangles = !isExternalGltf(path)};
    }
    nlohmann::json document;
    int version = 0;
    std::string error;
    std::filesystem::path sourcePath;
    io::DocumentText contents;
    if (!io::readDocument(path, contents, error) || !contents ||
        !parseSceneDocumentHeader(path, *contents, document, version, error) || version == kSceneDocumentVersion ||
        !readSingleSceneSource(document, path, sourcePath, error)) {
        return {};
    }
    // Baked distance fields, surface cards, and non-.gltf containers (e.g. .glb) require full source load.
    const auto normalizedSource = normalizedPath(sourcePath);
    const auto world = document.find("world");
    return {.path = normalizedSource,
        .requiresSourceTriangles = !isExternalGltf(normalizedSource) ||
            (world != document.end() && world->contains("realtimeGI"))};
}

bool SceneDocument::load(const std::filesystem::path& path)
{
    return loadInternal(path, {}, false);
}

bool SceneDocument::load(
    const std::filesystem::path& path,
    const SceneLoadProgressCallback& progressCallback)
{
    return loadInternal(path, progressCallback, false);
}

bool SceneDocument::loadDeferredMeshlets(
    const std::filesystem::path& path,
    const SceneLoadProgressCallback& progressCallback)
{
    return loadInternal(path, progressCallback, true);
}

bool SceneDocument::loadStreamMetadata(const std::filesystem::path& path,
    const SceneLoadProgressCallback& progressCallback)
{
    return loadInternal(path, progressCallback, false, true);
}

bool SceneDocument::loadInternal(
    const std::filesystem::path& path,
    const SceneLoadProgressCallback& progressCallback,
    bool deferMeshletBuild, bool streamMetadata)
{
    SceneDocument candidate;
    if (!candidate.loadInternalInPlace(
            path,
            progressCallback,
            deferMeshletBuild, streamMetadata)) {
        if (!valid()) {
            *this = std::move(candidate);
        } else {
            documentWarning_ = candidate.documentWarning_;
            if (documentWarning_.empty()) {
                documentWarning_ = candidate.lastLoadResult().error;
            }
        }
        return false;
    }
    *this = std::move(candidate);
    return true;
}

bool SceneDocument::loadInternalInPlace(
    const std::filesystem::path& path,
    const SceneLoadProgressCallback& progressCallback,
    bool deferMeshletBuild, bool streamMetadata)
{
    clear();
    documentWarning_.clear();

    std::filesystem::path sourcePath = path;
    std::filesystem::path documentPath;
    bool compositionDocument = false;
    std::vector<SceneSourceDesc> compositionSources;
    if (isSceneDocumentPath(path)) {
        nlohmann::json document;
        std::string error;
        int version = 0;
        if (!io::readDocument(path, savedDocumentText_, error) || !savedDocumentText_ ||
            !parseSceneDocumentHeader(path, *savedDocumentText_, document, version, error)) {
            documentWarning_ = error.empty() ? "Scene document not found: " + io::pathUtf8(path) : std::move(error);
            return false;
        }
        if (version == kSceneDocumentVersion) {
            if (!parseCompositeSources(document, path, compositionSources, error)) {
                documentWarning_ = std::move(error);
                return false;
            }
            compositionDocument = true;
            documentPath = normalizedPath(path);
            sourcePath = documentPath;
        } else {
            if (!readSingleSceneSource(document, path, sourcePath, error)) {
                documentWarning_ = std::move(error);
                return false;
            }
            documentPath = path;
        }
    }

    sourcePath = normalizedPath(sourcePath);
    const SceneLoadProgressCallback sceneProgress = progressCallback
        ? SceneLoadProgressCallback([&progressCallback](const SceneLoadProgress& sourceProgress) {
            SceneLoadProgress progress = sourceProgress;
            progress.status = SceneLoadStatus::Running;
            progress.fraction *= 0.95f;
            if (progress.phase == SceneLoadPhase::Completed) {
                progress.phase = SceneLoadPhase::Finalizing;
            }
            return progressCallback(progress);
        })
        : SceneLoadProgressCallback{};
    bool loaded = false;
    if (compositionDocument) {
        if (streamMetadata) {
            documentWarning_ = "Streamed scene loading requires a single external glTF source.";
            return false;
        }
        std::string error;
        loaded = Scene::compose(
            std::move(compositionSources),
            error,
            documentPath,
            sceneProgress,
            deferMeshletBuild);
        if (!loaded) {
            documentWarning_ = error.empty()
                ? "Failed to compose scene document."
                : std::move(error);
        }
    } else {
        loaded = streamMetadata
            ? Scene::loadStreamMetadata(sourcePath, sceneProgress)
            : deferMeshletBuild
            ? Scene::loadDeferredMeshlets(sourcePath, sceneProgress)
            : Scene::load(sourcePath, sceneProgress);
    }
    if (!loaded) {
        return false;
    }
    appendWarning(documentWarning_, lastLoadResult().warning);

    sourcePath_ = sourcePath;
    documentPath_ = documentPath.empty()
        ? sidecarPathForSource(sourcePath_)
        : normalizedPath(documentPath);
    compositionDocument_ = compositionDocument;
    importedMaterials_ = materials();

    // A directly opened document was already read to locate its sources.
    // Apply that exact snapshot even if a DCC publishes a newer one during import.
    std::string readError;
    if ((documentPath.empty() && !io::readDocument(documentPath_, savedDocumentText_, readError)) ||
        (savedDocumentText_ && !applySidecar(documentPath_))) {
        if (!readError.empty()) { documentWarning_ = std::move(readError); }
        Scene::clear();
        decalPresentations_.clear();
        worldItemPresentations_.clear();
        sourcePath_.clear();
        documentPath_.clear();
        compositionDocument_ = false;
        return false;
    }
    importVirtualLights();
    if (progressCallback && !progressCallback(SceneLoadProgress{
            .status = SceneLoadStatus::Running,
            .phase = SceneLoadPhase::Finalizing,
            .fraction = 0.99f,
            .completedUnits = 1,
            .totalUnits = 1,
            .currentItem = io::pathUtf8(documentPath_),
        })) {
        Scene::clear();
        decalPresentations_.clear();
        worldItemPresentations_.clear();
        sourcePath_.clear();
        documentPath_.clear();
        compositionDocument_ = false;
        documentWarning_ = "Scene load cancelled.";
        return false;
    }
    dirty_ = false;
    if (progressCallback) {
        (void)progressCallback(SceneLoadProgress{
            .status = SceneLoadStatus::Succeeded,
            .phase = SceneLoadPhase::Completed,
            .fraction = 1.0f,
            .completedUnits = 1,
            .totalUnits = 1,
            .currentItem = io::pathUtf8(sourcePath_),
        });
    }
    return true;
}

void SceneDocument::clear()
{
    Scene::clear();
    sourcePath_.clear();
    documentPath_.clear();
    savedDocumentText_.reset();
    saveConflict_.reset();
    heightFieldPath_.clear();
    heightField_.reset();
    terrainCameraClearance_ = 0.0f;
    terrainPrototypeNames_ = {};
    terrainPrototypes_.fill(kNullSceneEntity);
    terrainPlacements_.clear();
    terrainSourceNodeCount_ = 0;
    documentWarning_.clear();
    environment_ = EnvironmentSettings{};
    (*lighting_) = LightingSettings{};
    importedLightSources_.clear();
    importedMaterials_.clear();
    materialAssets_.clear();
    decalPresentations_.clear();
    worldItemPresentations_.clear();
    sidecarLoaded_ = false;
    hasEnvironmentSettings_ = false;
    compositionDocument_ = false;
    dirty_ = false;
}

bool SceneDocument::setNodeLocalMatrix(int32_t nodeIndex, const float4x4& localMatrix)
{
    const auto object = objectForNode(nodeIndex);
    return object && setObjectLocalMatrix(object.entity(), localMatrix);
}

bool SceneDocument::setObjectLocalMatrix(SceneEntity object, const float4x4& localMatrix)
{
    if (findTerrainPlacement(object)) {
        // Anchors are scene roots, so their local and world translations coincide.
        return setObjectWorldMatrix(object, localMatrix);
    }
    const ConstSceneObject sceneObject = sceneGraph().object(object);
    if (!sceneObject || !sceneObject.hasComponent<SourceNodeComponent>() ||
        !Scene::setObjectLocalMatrix(object, localMatrix)) {
        return false;
    }
    setDirty(true);
    return true;
}

bool SceneDocument::setObjectWorldMatrix(SceneEntity object, const float4x4& worldMatrix)
{
    if (auto* placement = findTerrainPlacement(object)) {
        const auto surface = heightField_->sample(worldMatrix.a03, worldMatrix.a23);
        if (!surface || !Scene::setObjectWorldMatrix(object, terrainPlacementTransform(*surface))) {
            return false;
        }
        placement->worldX = surface->position.x;
        placement->worldZ = surface->position.z;
        setDirty(true);
        return true;
    }
    const ConstSceneObject sceneObject = sceneGraph().object(object);
    if (!sceneObject || !sceneObject.hasComponent<SourceNodeComponent>() ||
        !Scene::setObjectWorldMatrix(object, worldMatrix)) {
        return false;
    }
    setDirty(true);
    return true;
}

TerrainPlacement* SceneDocument::findTerrainPlacement(SceneEntity object)
{
    return const_cast<TerrainPlacement*>(terrainPlacementForObject(object));
}

const TerrainPlacement* SceneDocument::terrainPlacementForObject(SceneEntity object) const
{
    if (object == kNullSceneEntity) { return nullptr; }
    const auto found = std::ranges::find(terrainPlacements_, object, &TerrainPlacement::object);
    return found != terrainPlacements_.end() ? &*found : nullptr;
}

SceneEntity SceneDocument::terrainPlacementObject(uint64_t id) const
{
    const auto found = std::ranges::find(terrainPlacements_, id, &TerrainPlacement::id);
    return found != terrainPlacements_.end() ? found->object : kNullSceneEntity;
}

SceneEntity SceneDocument::instantiateTerrainPlacement(const TerrainPlacement& placement, const TerrainSurfaceSample& surface)
{
    const size_t kind = static_cast<size_t>(placement.kind);
    return instantiateMesh(terrainPrototypes_[kind],
        std::string(kTerrainObjectNames[kind]) + " " + std::to_string(placement.id), terrainPlacementTransform(surface));
}

std::optional<uint64_t> SceneDocument::addTerrainPlacement(TerrainPlacementKind kind, float worldX, float worldZ,
    std::string& error)
{
    error.clear();
    if (!supportsTerrainPlacement() || static_cast<size_t>(kind) >= terrainPrototypes_.size()) {
        error = "The scene has no terrain placement prototype for this kind.";
        return std::nullopt;
    }
    const auto surface = heightField_->sample(worldX, worldZ);
    if (!surface) {
        error = "Terrain placement is outside the source heightfield.";
        return std::nullopt;
    }
    const auto last = std::ranges::max_element(terrainPlacements_, {}, &TerrainPlacement::id);
    const uint64_t lastId = last != terrainPlacements_.end() ? last->id : 0;
    if (lastId == UINT64_MAX) {
        error = "Terrain placement IDs are exhausted.";
        return std::nullopt;
    }
    TerrainPlacement placement{lastId + 1u, kind, worldX, worldZ};
    placement.object = instantiateTerrainPlacement(placement, *surface);
    if (placement.object == kNullSceneEntity) {
        error = "Could not instantiate the terrain placement mesh.";
        return std::nullopt;
    }
    terrainPlacements_.push_back(placement);
    setDirty(true);
    return placement.id;
}

bool SceneDocument::setTerrainPlacementEnabled(uint64_t id, bool enabled, std::string& error)
{
    error.clear();
    const auto found = std::ranges::find(terrainPlacements_, id, &TerrainPlacement::id);
    if (found == terrainPlacements_.end()) {
        error = "Terrain placement no longer exists.";
        return false;
    }
    if (found->enabled != enabled && found->object != kNullSceneEntity && !setObjectVisible(found->object, enabled)) {
        error = "Could not update terrain placement visibility.";
        return false;
    }
    found->enabled = enabled;
    setDirty(true);
    return true;
}

bool SceneDocument::setRenderNodeLocalTransform(int32_t renderNodeIndex, const float4x4& localTransform)
{
    if (!Scene::setRenderNodeLocalTransform(renderNodeIndex, localTransform)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setRenderNodeWorldTransform(int32_t renderNodeIndex, const float4x4& worldTransform)
{
    if (!Scene::setRenderNodeWorldTransform(renderNodeIndex, worldTransform)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setRenderNodeLocalOffset(int32_t renderNodeIndex, const float3& localOffset)
{
    if (!Scene::setRenderNodeLocalOffset(renderNodeIndex, localOffset)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setRenderNodeWorldPosition(int32_t renderNodeIndex, const float3& worldPosition)
{
    if (!Scene::setRenderNodeWorldPosition(renderNodeIndex, worldPosition)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setMaterialProperties(int32_t materialIndex, const RenderMaterial& properties)
{
    if (!Scene::setMaterialProperties(materialIndex, properties)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setDecal(RenderDecal decal, const std::filesystem::path& baseColorFile,
    const std::filesystem::path& roughnessFile)
{
    if (!Scene::setDecal(decal, baseColorFile, roughnessFile)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::removeDecal(uint32_t id)
{
    if (!Scene::removeDecal(id)) { return false; }
    decalPresentations_.erase(id);
    setDirty(true);
    return true;
}

bool SceneDocument::setGroomInstance(GroomInstance instance)
{
    if (!Scene::setGroomInstance(std::move(instance))) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::removeGroomInstance(uint32_t id)
{
    if (!Scene::removeGroomInstance(id)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setGroomInstanceTransform(uint32_t id, const float4x4& localTransform)
{
    if (!Scene::setGroomInstanceTransform(id, localTransform)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setGroomInstanceVisible(uint32_t id, bool visible)
{
    if (!Scene::setGroomInstanceVisible(id, visible)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setShellFurInstance(ShellFurInstance instance)
{
    if (!Scene::setShellFurInstance(std::move(instance))) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::removeShellFurInstance(uint32_t id)
{
    if (!Scene::removeShellFurInstance(id)) { return false; }
    setDirty(true);
    return true;
}

bool SceneDocument::setShellFurInstanceVisible(uint32_t id, bool visible)
{
    if (!Scene::setShellFurInstanceVisible(id, visible)) { return false; }
    setDirty(true);
    return true;
}

SceneEntity SceneDocument::decalSceneGraphParent(uint32_t id) const
{
    const auto presentation = decalPresentations_.find(id);
    return presentation == decalPresentations_.end() ? kNullSceneEntity : presentation->second.parent;
}

std::string_view SceneDocument::decalName(uint32_t id) const
{
    const auto presentation = decalPresentations_.find(id);
    return presentation == decalPresentations_.end() ? std::string_view{} : presentation->second.name;
}

SceneEntity SceneDocument::worldItemSceneGraphParent(WorldItemId item) const
{
    const auto presentation = worldItemPresentations_.find({item.type, item.id});
    return presentation == worldItemPresentations_.end() ? kNullSceneEntity : presentation->second.parent;
}

std::string_view SceneDocument::worldItemName(WorldItemId item) const
{
    const auto findName = [id = item.id](const auto& lights) -> std::string_view {
        const auto found = std::ranges::find(lights, id, &std::ranges::range_value_t<decltype(lights)>::stableId);
        return found == lights.end() ? std::string_view{} : found->name;
    };
    switch (item.type) {
    case WorldItemType::PunctualLight: return findName(lighting_->lights);
    case WorldItemType::RectLight: return findName(lighting_->rectLights);
    case WorldItemType::LocalFogVolume: {
        const auto presentation = worldItemPresentations_.find({item.type, item.id});
        return presentation == worldItemPresentations_.end() ? std::string_view{} : presentation->second.name;
    }
    }
    return {};
}

void SceneDocument::pruneWorldItemPresentations()
{
    std::erase_if(worldItemPresentations_, [&](const auto& entry) {
        const auto [type, id] = entry.first;
        const auto missing = [id](const auto& items) {
            return std::ranges::find(items, id, &std::ranges::range_value_t<decltype(items)>::stableId) == items.end();
        };
        switch (type) {
        case WorldItemType::LocalFogVolume: return missing(worldEnvironment_->volumetricFog.localVolumes);
        case WorldItemType::PunctualLight: return missing(lighting_->lights);
        case WorldItemType::RectLight: return missing(lighting_->rectLights);
        }
        return false;
    });
}

bool SceneDocument::setMaterialAsset(int32_t materialIndex, std::string_view uri,
    const std::filesystem::path& assetRoot, std::string& error)
{
    if (materialIndex < 0 || size_t(materialIndex) >= importedMaterials_.size()) {
        error = "Invalid material source identity";
        return false;
    }
    material::MaterialAssetLibrary library(assetRoot);
    material::ResolvedMaterialInstance instance;
    const auto previous = materialAssets_.find(materialIndex);
    const bool replaceOwned = previous != materialAssets_.end() && previous->second.ownsValueProgram;
    if (!library.resolve(uri, instance, error) ||
        !applyMaterialInstance(materialIndex, instance, library, importedMaterials_[materialIndex], error, replaceOwned)) { return false; }
    materialAssets_[materialIndex] = {std::string(uri), library.root(), materials()[materialIndex], !instance.definition.surfaceProgram.empty()};
    setDirty(true);
    return true;
}

bool SceneDocument::reloadMaterialAsset(int32_t materialIndex, std::string& error)
{
    const auto found = materialAssets_.find(materialIndex);
    if (found == materialAssets_.end()) { error = "Material has no asset binding"; return false; }
    const auto old = found->second;
    auto overrides = serializeMaterialProperties(materials()[materialIndex]);
    const auto previous = serializeMaterialProperties(old.resolved);
    for (const auto& [name, value] : previous.items()) {
        // Legacy Value programs remain scene-owned; Slab definitions own their code/default inputs.
        if (!old.ownsValueProgram && (name == "valueProgram" || name == "materialGraphSource" || name == "valueParameters" || name == "valueParameterMetadata")) { continue; }
        if (name == "featurePolicies" && overrides.contains(name)) {
            for (const auto& [feature, policy] : value.items()) {
                if (overrides[name].contains(feature) && overrides[name][feature] == policy) { overrides[name].erase(feature); }
            }
            if (overrides[name].empty()) { overrides.erase(name); }
        }
        if (overrides.contains(name) && overrides[name] == value) { overrides.erase(name); }
    }
    // Validate local values against the resolved asset baseline before publishing.
    material::MaterialAssetLibrary library(old.root);
    material::ResolvedMaterialInstance instance;
    if (!library.resolve(old.uri, instance, error)) { return false; }
    RenderMaterial check = materials()[materialIndex];
    if (old.ownsValueProgram) {
        check.valueProgram.clear();
        check.materialGraphSource.clear();
        check.valueParameters = {};
        check.valueParameterMetadata.clear();
    }
    if (!material::lowerMaterialInstance(instance, [](std::string_view) -> int32_t { return 0; }, check, error)) {
        return false;
    }
    if (!parseMaterialProperties(overrides, check, error)) { return false; }
    if (!applyMaterialInstance(materialIndex, instance, library, importedMaterials_[materialIndex], error, old.ownsValueProgram)) { return false; }
    materialAssets_[materialIndex] = {old.uri, old.root, materials()[materialIndex], !instance.definition.surfaceProgram.empty()};
    auto edited = materials()[materialIndex];
    if (!parseMaterialProperties(overrides, edited, error)) { return false; }
    (void)Scene::setMaterialProperties(materialIndex, edited);
    setDirty(true);
    return true;
}

bool SceneDocument::setObjectCameraProperties(
    SceneEntity object,
    const CameraProperties& properties)
{
    const ConstSceneObject sceneObject = sceneGraph().object(object);
    if (!sceneObject || !sceneObject.hasComponent<SourceNodeComponent>() ||
        !Scene::setObjectCameraProperties(object, properties)) {
        return false;
    }
    setDirty(true);
    return true;
}

bool SceneDocument::setObjectLightProperties(
    SceneEntity object,
    const LightProperties& properties)
{
    const ConstSceneObject sceneObject = sceneGraph().object(object);
    const auto* component = sceneObject.tryGetComponent<LightComponent>();
    const bool virtualized = component != nullptr && component->renderLightIndex >= 0 &&
        static_cast<size_t>(component->renderLightIndex) < lights().size() &&
        lights()[static_cast<size_t>(component->renderLightIndex)].virtualLightSceneIdentity != 0;
    auto native = std::find_if(lighting_->lights.begin(), lighting_->lights.end(), [object](const auto& light) {
        return light.imported && light.imported->object == object;
    });
    if (virtualized && native == lighting_->lights.end()) { return false; }
    if (!sceneObject || !sceneObject.hasComponent<SourceNodeComponent>() ||
        !Scene::setObjectLightProperties(object, properties)) {
        return false;
    }
    if (native != lighting_->lights.end()) { native->properties = properties; }
    setDirty(true);
    return true;
}

bool SceneDocument::setSourceMountMatrix(
    std::string_view sourceId,
    const float4x4& mountMatrix)
{
    if (!Scene::setSourceMountMatrix(sourceId, mountMatrix)) {
        return false;
    }
    setDirty(true);
    return true;
}

bool SceneDocument::setSourceEnabled(std::string_view sourceId, bool enabled)
{
    if (!Scene::setSourceEnabled(sourceId, enabled)) {
        return false;
    }
    setDirty(true);
    return true;
}

bool SceneDocument::setEnvironment(EnvironmentSettings environment)
{
    environment.intensity = std::isfinite(environment.intensity)
        ? std::max(environment.intensity, 0.0f)
        : 1.0f;
    environment.rotationDegrees = std::isfinite(environment.rotationDegrees)
        ? environment.rotationDegrees
        : 0.0f;
    if (environment_ == environment) {
        return false;
    }
    environment_ = std::move(environment);
    ++environmentLightingRevision_;
    hasEnvironmentSettings_ = true;
    setDirty(true);
    return true;
}

bool SceneDocument::setWorldEnvironment(environment::WorldEnvironment environment)
{
    if (!environment::validWorldEnvironment(environment)) {
        return false;
    }
    auto& volumes = environment.volumetricFog.localVolumes;
    normalizeWorldItemIdentities(volumes);
    if ((*worldEnvironment_) == environment && std::ranges::equal(worldEnvironment_->volumetricFog.localVolumes, volumes,
            std::ranges::equal_to{}, &LocalFogVolume::stableId, &LocalFogVolume::stableId)) {
        return false;
    }
    const auto previous = worldEnvironment_->snapshot();
    const auto next = environment.snapshot();
    if (!(worldEnvironment_->sun == environment.sun) || !(worldEnvironment_->moon == environment.moon) ||
        previous.celestial != next.celestial) {
        ++celestialRevision_;
    }
    if (worldEnvironment_->source != environment.source || !(worldEnvironment_->atmosphere == environment.atmosphere) ||
        !(previous.atmosphere == next.atmosphere)) {
        ++atmosphereRevision_;
    }
    if (!(worldEnvironment_->time == environment.time) || !(worldEnvironment_->astronomy == environment.astronomy)) {
        ++astronomyRevision_;
    }
    if (!(worldEnvironment_->weather == environment.weather)) { ++weatherRevision_; }
    (*worldEnvironment_) = std::move(environment);
    pruneWorldItemPresentations();
    ++environmentLightingRevision_;
    setDirty(true);
    return true;
}

bool SceneDocument::setLighting(LightingSettings lighting)
{
    if (!validLightingSettings(lighting)) {
        return false;
    }
    normalizePunctualLightIdentities(lighting);
    normalizeWorldItemIdentities(lighting.rectLights);
    // Validate and resolve every binding before publishing any edits. The UI
    // edits world poses; only changed poses need an inverse source transform.
    const auto& current = this->lighting();
    std::unordered_set<std::string> seen;
    for (auto& light : lighting.lights) {
        if (!light.imported) { continue; }
        const auto& binding = *light.imported;
        const std::string key = binding.sourceId + ':' + std::to_string(binding.sourceNodeIndex);
        const auto prior = std::find_if(current.lights.begin(), current.lights.end(), [&](const auto& value) {
            return value.imported && sameImportedSource(*value.imported, binding);
        });
        const auto* source = importedLightSource(*this, binding);
        if (!seen.emplace(key).second || prior == current.lights.end() ||
            binding.sceneIdentity != prior->imported->sceneIdentity ||
            binding.object != prior->imported->object) { return false; }
        const bool moved = !sameLightVector(light.position, prior->position);
        const bool rotated = !sameLightVector(light.direction, prior->direction);
        light.imported = prior->imported;
        if (light.imported->sceneIdentity == 0) {
            // Keep orphaned bindings disabled, but do not let a removed source
            // prevent editing exposure or the remaining lights in this document.
            if (moved || rotated || light.properties.type != prior->properties.type) { return false; }
            continue;
        }
        const auto* component = sceneGraph().object(light.imported->object).tryGetComponent<LightComponent>();
        // A new decal texture can replace the GPU resource snapshot while this imported light stays bound.
        if (source == nullptr || source->virtualLightSceneIdentity != binding.sceneIdentity ||
            component == nullptr || !compatibleImportedProperties(component->properties, light.properties)) {
            return false;
        }
        if (moved || rotated) {
            auto inverse = source->worldMatrix;
            inverse.Invert();
            if (!matrixNearlyEqual(source->worldMatrix * inverse, float4x4::Identity(), 0.001f)) { return false; }
            if (moved) { light.imported->localPosition = lightPosition(inverse, light.position); }
            if (rotated) { light.imported->localDirection = lightDirection(lightVector(inverse, light.direction)); }
        }
    }
    if (!validLightingSettings(lighting)) { return false; }
    for (const auto& light : lighting.lights) {
        if (light.imported && light.imported->sceneIdentity != 0) {
            // Keep the existing component inspector/undo and node overrides on
            // the same physical parameters as the native-light editor.
            (void)Scene::setObjectLightProperties(light.imported->object, light.properties);
        }
    }
    (*lighting_) = std::move(lighting);
    pruneWorldItemPresentations();
    ++environmentLightingRevision_;
    setDirty(true);
    return true;
}

const LightingSettings& SceneDocument::lighting() const
{
    for (auto& light : lighting_->lights) {
        if (!light.imported || light.imported->sceneIdentity == 0) { continue; }
        const auto* source = importedLightSource(*this, *light.imported);
        if (source == nullptr) { continue; }
        light.position = lightPosition(source->worldMatrix, light.imported->localPosition);
        light.direction = lightDirection(lightVector(source->worldMatrix, light.imported->localDirection));
    }
    return (*lighting_);
}

void SceneDocument::importVirtualLights()
{
    for (const auto& source : lights()) {
        const auto object = sceneGraph().object(source.object);
        const auto* node = object.tryGetComponent<SourceNodeComponent>();
        if (node == nullptr) { continue; }
        std::filesystem::path asset = filename();
        for (const auto& mounted : sources()) {
            if (mounted.id == node->sourceId) { asset = mounted.path; break; }
        }
        std::string extension = asset.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (extension != ".gltf" && extension != ".glb") { continue; }
        ImportedLightBinding binding{.sourceId = node->sourceId, .sourceNodeIndex = node->sourceNodeIndex,
            .sceneIdentity = resourceIdentity(), .object = source.object};
        (void)virtualizeImportedLight(source.object);
        const bool known = std::any_of(importedLightSources_.begin(), importedLightSources_.end(), [&](const auto& value) {
            return sameImportedSource(value, binding);
        });
        const bool exists = std::any_of(lighting_->lights.begin(), lighting_->lights.end(), [&](const auto& value) {
            return value.imported && sameImportedSource(*value.imported, binding);
        });
        if (!known && exists) { importedLightSources_.push_back(binding); }
        if (known || exists) { continue; }
        const auto* component = object.tryGetComponent<LightComponent>();
        if (component == nullptr || !validLightProperties(component->properties)) {
            appendWarning(documentWarning_, "Skipped invalid imported light: " + source.name);
            continue;
        }
        importedLightSources_.push_back(binding);
        PunctualLight light;
        light.name = source.name;
        light.properties = component->properties;
        light.imported = std::move(binding);
        lighting_->lights.push_back(std::move(light));
    }
    for (auto& light : lighting_->lights) {
        if (!light.imported) { continue; }
        auto& binding = *light.imported;
        const auto* source = importedLightSource(*this, binding);
        const auto* component = source != nullptr
            ? sceneGraph().object(source->object).tryGetComponent<LightComponent>() : nullptr;
        if (component != nullptr && component->properties.type == light.properties.type) {
            // Non-applicable fields are deliberately not serialized. Restore
            // their exact source defaults (tinygltf's pi/4 is rounded) before
            // checking the component editor's unchanged-field contract.
            if (light.properties.type != "spot") {
                light.properties.innerConeAngle = component->properties.innerConeAngle;
                light.properties.outerConeAngle = component->properties.outerConeAngle;
            }
        }
        if (source == nullptr || source->virtualLightSceneIdentity != resourceIdentity() ||
            component == nullptr || !compatibleImportedProperties(component->properties, light.properties)) {
            binding.sceneIdentity = 0;
            binding.object = kNullSceneEntity;
            appendWarning(documentWarning_, "Imported virtual light has no matching glTF source: " + light.name);
            continue;
        }
        binding.sceneIdentity = resourceIdentity();
        binding.object = source->object;
        (void)Scene::setObjectLightProperties(source->object, light.properties);
    }
    (void)lighting();
}

bool SceneDocument::applySidecar(const std::filesystem::path& path)
{
    nlohmann::json document;
    std::optional<PunctualLight> legacySun;
    std::string error;
    int version = 0;
    if (!parseSceneDocumentHeader(path, *savedDocumentText_, document, version, error)) {
        documentWarning_ = std::move(error);
        return false;
    }
    if (version == kSceneDocumentVersion) {
        std::vector<SceneSourceDesc> declaredSources;
        if (!parseCompositeSources(document, path, declaredSources, documentWarning_)) {
            return false;
        }
        if (!compositionDocument_ || normalizedPath(path) != normalizedPath(sourcePath_) ||
            declaredSources.size() != sources().size()) {
            documentWarning_ = "Scene document sources do not match the loaded composition.";
            return false;
        }
        for (size_t index = 0; index < declaredSources.size(); ++index) {
            const SceneSourceDesc& declared = declaredSources[index];
            const SceneSourceDesc& loaded = sources()[index];
            if (declared.id != loaded.id ||
                normalizedPath(declared.path) != normalizedPath(loaded.path) ||
                declared.enabled != loaded.enabled ||
                !matrixNearlyEqual(declared.mountMatrix, loaded.mountMatrix)) {
                documentWarning_ = "Scene document source '" + declared.id +
                    "' does not match the loaded composition.";
                return false;
            }
        }
    } else {
        std::filesystem::path declaredSource;
        if (!readSingleSceneSource(document, path, declaredSource, documentWarning_)) {
            return false;
        }
        if (normalizedPath(declaredSource) != normalizedPath(sourcePath_)) {
            documentWarning_ = "Scene document source does not match the loaded asset.";
            return false;
        }
        if (document.value("sceneIndex", kInvalidSceneIndex) != sceneIndex()) {
            documentWarning_ = "Scene document sceneIndex does not match the loaded scene.";
            return false;
        }
    }

    environment_ = EnvironmentSettings{};
    (*lighting_) = LightingSettings{};
    (*worldEnvironment_) = environment::WorldEnvironment{};
    if (version >= 2 && document.contains("world")) {
        if (!document["world"].is_object()) {
            appendWarning(documentWarning_, "Ignored a non-object world setting.");
        } else {
            const nlohmann::json& world = document["world"];
            const auto readPresentation = [&](const nlohmann::json& value, WorldItemId item, const char* description) {
                SceneGraphPresentation presentation;
                if (item.type == WorldItemType::LocalFogVolume) {
                    if (const auto name = value.find("name"); name != value.end()) {
                        if (name->is_string()) { presentation.name = name->get<std::string>(); }
                        else { appendWarning(documentWarning_, "Skipped invalid name for local fog volume."); }
                    }
                }
                if (const auto parent = value.find("sceneGraphParent"); parent != value.end()) {
                    if (!parent->is_object() || !parent->contains("sourceId") || !(*parent)["sourceId"].is_string() ||
                        (*parent)["sourceId"].get_ref<const std::string&>().empty() || !parent->contains("nodeIndex") ||
                        !readInteger((*parent)["nodeIndex"], presentation.parentNodeIndex) || presentation.parentNodeIndex < 0) {
                        appendWarning(documentWarning_, std::string("Skipped invalid Scene Graph parent for ") + description + '.');
                    } else {
                        presentation.parentSourceId = (*parent)["sourceId"].get<std::string>();
                        presentation.parent = objectForSourceNode(presentation.parentSourceId, presentation.parentNodeIndex).entity();
                        if (presentation.parent == kNullSceneEntity) {
                            appendWarning(documentWarning_, std::string("Scene Graph parent is unavailable for ") + description + '.');
                        }
                    }
                }
                if (!presentation.name.empty() || !presentation.parentSourceId.empty()) {
                    worldItemPresentations_.emplace(std::pair{item.type, item.id}, std::move(presentation));
                }
            };
            if (const auto settings = world.find("realtimeGI"); settings != world.end()) {
                realtimeGI_ = parseRealtimeGI(*settings, path.parent_path(), documentWarning_);
                if (!realtimeGI_) { return false; }
            }
            if (world.contains("lighting")) {
                const auto& lighting = world["lighting"];
                if (!lighting.is_object() ||
                    (lighting.contains("exposureEV100") && !lighting["exposureEV100"].is_number()) ||
                    (lighting.contains("lights") && !lighting["lights"].is_array()) ||
                    (lighting.contains("rectLights") && !lighting["rectLights"].is_array())) {
                    documentWarning_ = "Invalid world.lighting settings.";
                    return false;
                }
                lighting_->exposureEV100 = lighting.value("exposureEV100", 0.0f);
                if (lighting.contains("autoExposure")) {
                    const auto& value = lighting["autoExposure"];
                    auto& exposure = lighting_->autoExposure;
                    if (!value.is_object() || (value.contains("enabled") && !value["enabled"].is_boolean())) {
                        documentWarning_ = "Invalid world.lighting.autoExposure settings.";
                        return false;
                    }
                    exposure.enabled = value.value("enabled", exposure.enabled);
                    const std::pair<const char*, float*> fields[] = {
                        {"minEV100", &exposure.minEV100}, {"maxEV100", &exposure.maxEV100},
                        {"compensation", &exposure.compensation}, {"lowPercent", &exposure.lowPercent},
                        {"highPercent", &exposure.highPercent}, {"histogramMinEV100", &exposure.histogramMinEV100},
                        {"histogramMaxEV100", &exposure.histogramMaxEV100}, {"speedUp", &exposure.speedUp},
                        {"speedDown", &exposure.speedDown}, {"transitionDistance", &exposure.transitionDistance},
                    };
                    for (const auto& [key, destination] : fields) {
                        if (!value.contains(key)) { continue; }
                        if (!value[key].is_number()) {
                            documentWarning_ = std::string("Invalid auto exposure field: ") + key;
                            return false;
                        }
                        *destination = value[key].get<float>();
                    }
                    if (!validAutoExposureSettings(exposure)) {
                        documentWarning_ = "Invalid auto exposure range or adaptation speed.";
                        return false;
                    }
                } else {
                    // Sidecars written before auto exposure preserve their manual appearance.
                    lighting_->autoExposure.enabled = false;
                }
                if (lighting.contains("importedSources")) {
                    if (!lighting["importedSources"].is_array()) {
                        documentWarning_ = "world.lighting.importedSources must be an array.";
                        return false;
                    }
                    for (const auto& value : lighting["importedSources"]) {
                        ImportedLightBinding binding;
                        if (!parseImportedSource(value, binding) ||
                            std::any_of(importedLightSources_.begin(), importedLightSources_.end(), [&](const auto& prior) {
                                return sameImportedSource(prior, binding);
                            })) {
                            documentWarning_ = "Invalid or duplicate imported light source.";
                            return false;
                        }
                        importedLightSources_.push_back(std::move(binding));
                    }
                }
                if (lighting.contains("lights")) {
                    IESProfileCache iesProfiles;
                    for (const auto& value : lighting["lights"]) {
                        PunctualLight light;
                        std::string reason;
                        if (!value.is_object() || !value.contains("type") ||
                            !value["type"].is_string() ||
                            (value.contains("name") && !value["name"].is_string()) ||
                            (value.contains("enabled") && !value["enabled"].is_boolean())) {
                            documentWarning_ = "Invalid world.lighting light.";
                            return false;
                        }
                        light.properties.type = value["type"].get<std::string>();
                        if (!parseLightProperties(value, light.properties, light.properties, reason)) {
                            documentWarning_ = "Invalid world.lighting light: " + reason;
                            return false;
                        }
                        if (!parseIESLightSettings(value, path.parent_path(), iesProfiles, light, reason)) {
                            documentWarning_ = "Invalid world.lighting light: " + reason;
                            return false;
                        }
                        auto readVector = [&](const char* key, float3& vector) {
                            if (!value.contains(key)) { return true; }
                            return readOptionalColor(nlohmann::json{{"color", value[key]}}, vector, reason);
                        };
                        if (!readVector("position", light.position) ||
                            !readVector("direction", light.direction)) {
                            documentWarning_ = "Invalid world.lighting pose: " + reason;
                            return false;
                        }
                        light.name = value.value("name", "Light");
                        light.enabled = value.value("enabled", true);
                        if (value.contains("source")) {
                            ImportedLightBinding binding;
                            if (!parseImportedSource(value["source"], binding) ||
                                std::any_of(lighting_->lights.begin(), lighting_->lights.end(), [&](const auto& prior) {
                                    return prior.imported && sameImportedSource(*prior.imported, binding);
                                })) {
                                documentWarning_ = "Invalid or duplicate virtual light source binding.";
                                return false;
                            }
                            light.imported = std::move(binding);
                        }
                        if (light.properties.type == "directional") {
                            if (legacySun) {
                                documentWarning_ = "Multiple legacy directional lights require explicit Sun/Moon migration.";
                                return false;
                            }
                            const auto& direction = light.direction;
                            if (!validLightProperties(light.properties) ||
                                double(direction.x) * direction.x + double(direction.y) * direction.y +
                                    double(direction.z) * direction.z < 1e-12 ||
                                (light.imported &&
                                    double(light.imported->localDirection.x) * light.imported->localDirection.x +
                                    double(light.imported->localDirection.y) * light.imported->localDirection.y +
                                    double(light.imported->localDirection.z) * light.imported->localDirection.z < 1e-12)) {
                                documentWarning_ = "Invalid legacy directional light.";
                                return false;
                            }
                            legacySun = std::move(light);
                        } else {
                            if (!light.imported) {
                                readPresentation(value, {WorldItemType::PunctualLight, light.stableId}, "punctual light");
                            }
                            lighting_->lights.push_back(std::move(light));
                        }
                    }
                }
                if (lighting.contains("rectLights")) {
                    for (const auto& value : lighting["rectLights"]) {
                        RectLight light;
                        std::string reason;
                        if (!parseRectLight(value, light, reason)) {
                            documentWarning_ = "Invalid world.lighting rect light: " + reason;
                            return false;
                        }
                        lighting_->rectLights.push_back(std::move(light));
                    }
                    normalizeWorldItemIdentities(lighting_->rectLights);
                    for (size_t index = 0; index < lighting_->rectLights.size(); ++index) {
                        readPresentation(lighting["rectLights"][index],
                            {WorldItemType::RectLight, lighting_->rectLights[index].stableId}, "rect light");
                    }
                }
                normalizePunctualLightIdentities((*lighting_));
                if (!validLightingSettings((*lighting_))) {
                    documentWarning_ = "Invalid world.lighting physical values or light direction.";
                    return false;
                }
            }
            if (world.contains("environment")) {
                if (!world["environment"].is_object()) {
                    appendWarning(documentWarning_, "Ignored a non-object world.environment setting.");
                } else {
                    const nlohmann::json& environment = world["environment"];
                    if (environment.contains("source")) {
                        if (!environment["source"].is_string()) {
                            documentWarning_ = "world.environment.source must be hdri or physicalAtmosphere.";
                            return false;
                        }
                        const auto source = environment["source"].get<std::string>();
                        if (source == "hdri") {
                            worldEnvironment_->source = environment::EnvironmentSource::HDRI;
                        } else if (source == "physicalAtmosphere") {
                            worldEnvironment_->source = environment::EnvironmentSource::PhysicalAtmosphere;
                        } else {
                            documentWarning_ = "world.environment.source must be hdri or physicalAtmosphere.";
                            return false;
                        }
                    }
                    if (environment.contains("atmosphere")) {
                        std::string reason;
                        if (!parseAtmosphere(environment["atmosphere"], worldEnvironment_->atmosphere, reason)) {
                            documentWarning_ = "Invalid world.environment.atmosphere: " + reason;
                            return false;
                        }
                    }
                    if (environment.contains("volumetricFog")) {
                        std::string reason;
                        const auto& value = environment["volumetricFog"];
                        if (!parseVolumetricFog(value, worldEnvironment_->volumetricFog, reason)) {
                            documentWarning_ = "Invalid world.environment.volumetricFog: " + reason;
                            return false;
                        }
                        auto& volumes = worldEnvironment_->volumetricFog.localVolumes;
                        normalizeWorldItemIdentities(volumes);
                        for (size_t index = 0; index < volumes.size(); ++index) {
                            readPresentation(value["localVolumes"][index],
                                {WorldItemType::LocalFogVolume, volumes[index].stableId}, "local fog volume");
                        }
                    }
                    if (environment.contains("time")) {
                        std::string reason;
                        if (!parseEnvironmentTime(environment["time"], worldEnvironment_->time, reason)) {
                            documentWarning_ = "Invalid world.environment.time: " + reason;
                            return false;
                        }
                    }
                    if (environment.contains("astronomy")) {
                        std::string reason;
                        if (!parseAstronomy(environment["astronomy"], worldEnvironment_->astronomy, reason)) {
                            documentWarning_ = "Invalid world.environment.astronomy: " + reason;
                            return false;
                        }
                    }
                    if (environment.contains("weather")) {
                        std::string reason;
                        if (!parseWeather(environment["weather"], worldEnvironment_->weather, reason)) {
                            documentWarning_ = "Invalid world.environment.weather: " + reason;
                            return false;
                        }
                    }
                    for (const auto& [name, destination] : {
                            std::pair{"sun", &worldEnvironment_->sun}, std::pair{"moon", &worldEnvironment_->moon}}) {
                        if (!environment.contains(name)) { continue; }
                        if (legacySun && std::string_view(name) == "sun") {
                            documentWarning_ = "Legacy directional light conflicts with world.environment.sun; explicit migration required.";
                            return false;
                        }
                        std::string reason;
                        if (!parseCelestialLight(environment[name], *destination, reason)) {
                            documentWarning_ = std::string("Invalid world.environment.") + name + ": " + reason;
                            return false;
                        }
                    }
                    if ((environment.contains("enabled") &&
                         !environment["enabled"].is_boolean()) ||
                        (environment.contains("visible") &&
                         !environment["visible"].is_boolean()) ||
                        (environment.contains("intensity") &&
                         !environment["intensity"].is_number()) ||
                        (environment.contains("rotationDegrees") &&
                         !environment["rotationDegrees"].is_number()) ||
                        (environment.contains("path") &&
                         !environment["path"].is_string())) {
                        documentWarning_ =
                            "Scene document world.environment fields have invalid types.";
                        return false;
                    }
                    if (environment.contains("colorSpace") &&
                        (!environment["colorSpace"].is_string() || !render::parseColorSpace(environment["colorSpace"].get<std::string>(), environment_.sourceColorSpace))) {
                        documentWarning_ = "Unsupported world.environment.colorSpace";
                        return false;
                    }
                    environment_.sourceColorSpaceExplicit = environment.contains("colorSpace");
                    hasEnvironmentSettings_ = true;
                    environment_.enabled = environment.value("enabled", true);
                    environment_.visible = environment.value("visible", true);
                    environment_.intensity = environment.value("intensity", 1.0f);
                    environment_.rotationDegrees = environment.value("rotationDegrees", 0.0f);
                    if (!std::isfinite(environment_.intensity)) {
                        environment_.intensity = 1.0f;
                    }
                    environment_.intensity = std::max(environment_.intensity, 0.0f);
                    if (!std::isfinite(environment_.rotationDegrees)) {
                        environment_.rotationDegrees = 0.0f;
                    }
                    if (environment.contains("path")) {
                        environment_.path = io::pathFromUtf8(environment["path"].get_ref<const std::string&>());
                        if (!environment_.path.empty() && environment_.path.is_relative()) {
                            environment_.path = path.parent_path() / environment_.path;
                        }
                        if (!environment_.path.empty()) {
                            environment_.path = normalizedPath(environment_.path);
                        }
                    }
                }
            }
        }
    }

    const nlohmann::json& overrides = document.contains("nodes")
        ? document["nodes"]
        : nlohmann::json::array();
    if (!overrides.is_array()) {
        documentWarning_ = "Scene document nodes field must be an array.";
        return false;
    }

    for (const nlohmann::json& overrideValue : overrides) {
        if (!overrideValue.is_object()) {
            appendWarning(documentWarning_, "Skipped a non-object node override.");
            continue;
        }
        if (!overrideValue.contains("nodeIndex") ||
            !overrideValue["nodeIndex"].is_number_integer()) {
            appendWarning(documentWarning_, "Skipped a node override with no integer nodeIndex.");
            continue;
        }
        int32_t serializedNodeIndex = kInvalidSceneIndex;
        if (overrideValue["nodeIndex"].is_number_unsigned()) {
            const uint64_t value = overrideValue["nodeIndex"].get<uint64_t>();
            if (value > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                appendWarning(documentWarning_, "Skipped an out-of-range node override.");
                continue;
            }
            serializedNodeIndex = static_cast<int32_t>(value);
        } else {
            const int64_t value = overrideValue["nodeIndex"].get<int64_t>();
            if (value < 0 || value > std::numeric_limits<int32_t>::max()) {
                appendWarning(documentWarning_, "Skipped an out-of-range node override.");
                continue;
            }
            serializedNodeIndex = static_cast<int32_t>(value);
        }
        int32_t nodeIndex = serializedNodeIndex;
        ConstSceneObject object;
        std::string nodeDescription = "node " + std::to_string(serializedNodeIndex);
        if (version == kSceneDocumentVersion) {
            if (!overrideValue.contains("sourceId") ||
                !overrideValue["sourceId"].is_string() ||
                overrideValue["sourceId"].get_ref<const std::string&>().empty()) {
                appendWarning(
                    documentWarning_,
                    "Skipped node " + std::to_string(serializedNodeIndex) +
                        " because it has no non-empty sourceId.");
                continue;
            }
            const std::string sourceId = overrideValue["sourceId"].get<std::string>();
            nodeDescription = "source '" + sourceId + "' node " +
                std::to_string(serializedNodeIndex);
            object = objectForSourceNode(sourceId, serializedNodeIndex);
            const SourceNodeComponent* sourceNode =
                object.tryGetComponent<SourceNodeComponent>();
            if (sourceNode == nullptr || sourceNode->nodeIndex < 0 ||
                static_cast<size_t>(sourceNode->nodeIndex) >= nodes().size()) {
                appendWarning(
                    documentWarning_,
                    "Skipped an out-of-range " + nodeDescription + " override.");
                continue;
            }
            nodeIndex = sourceNode->nodeIndex;
        } else {
            if (nodeIndex < 0 || static_cast<size_t>(nodeIndex) >= nodes().size()) {
                appendWarning(documentWarning_, "Skipped an out-of-range node override.");
                continue;
            }
            object = objectForNode(nodeIndex);
        }

        const SceneNode& node = nodes()[static_cast<size_t>(nodeIndex)];
        if (!overrideValue.contains("sourceName") ||
            !overrideValue["sourceName"].is_string() ||
            overrideValue["sourceName"].get<std::string>() != node.name) {
            appendWarning(
                documentWarning_,
                "Skipped " + nodeDescription + " because its sourceName changed.");
            continue;
        }
        bool recognizedOverride = false;
        if (overrideValue.contains("localMatrix")) {
            recognizedOverride = true;
            float4x4 matrix;
            std::string reason;
            if (!readMatrix(overrideValue["localMatrix"], matrix, reason)) {
                appendWarning(
                    documentWarning_,
                    "Skipped " + nodeDescription + " localMatrix because it is invalid: " +
                        reason + '.');
            } else if (!Scene::setObjectLocalMatrix(object.entity(), matrix)) {
                appendWarning(
                    documentWarning_,
                    "Skipped " + nodeDescription +
                        " localMatrix because the source node is not editable.");
            }
        }

        if (version >= 3) {
            const auto applyPrimitiveOverrides = [&](const char* field, bool legacyOffset) {
                const auto values = overrideValue.find(field);
                if (values == overrideValue.end()) { return; }
                recognizedOverride = true;
                const MeshComponent* mesh = object.tryGetComponent<MeshComponent>();
                if (mesh == nullptr || !values->is_array()) {
                    appendWarning(documentWarning_, "Skipped " + nodeDescription + ' ' + field + '.');
                    return;
                }
                for (const auto& value : *values) {
                    int32_t primitiveIndex = kInvalidSceneIndex;
                    float4x4 localTransform;
                    if (!readPrimitiveOverride(value, legacyOffset, primitiveIndex, localTransform)) {
                        appendWarning(documentWarning_, "Skipped an invalid " + nodeDescription + " primitive transform.");
                        continue;
                    }
                    const auto instance = std::ranges::find_if(mesh->renderNodeIndices, [&](int32_t renderNodeIndex) {
                        const auto& renderNode = renderNodes()[static_cast<size_t>(renderNodeIndex)];
                        const auto& primitive = renderPrimitives()[static_cast<size_t>(renderNode.renderPrimitiveIndex)];
                        return primitive.primitiveIndex == primitiveIndex && value["primitiveName"] == primitive.name;
                    });
                    if (instance == mesh->renderNodeIndices.end()) {
                        appendWarning(documentWarning_, "Skipped " + nodeDescription + " transform for a changed primitive.");
                    } else if (renderNodes()[static_cast<size_t>(*instance)].localTransform != localTransform &&
                        !Scene::setRenderNodeLocalTransform(*instance, localTransform)) {
                        appendWarning(documentWarning_, "Skipped an invalid " + nodeDescription + " primitive transform.");
                    }
                }
            };
            applyPrimitiveOverrides("primitiveOffsets", true);
            applyPrimitiveOverrides("primitiveTransforms", false);
        }

        if (version >= 3 && overrideValue.contains("camera")) {
            recognizedOverride = true;
            const CameraComponent* camera = object.tryGetComponent<CameraComponent>();
            if (camera == nullptr) {
                appendWarning(
                    documentWarning_,
                    "Skipped " + nodeDescription +
                        " camera override because the source node has no camera.");
            } else {
                CameraProperties properties;
                std::string reason;
                if (!parseCameraProperties(
                        overrideValue["camera"],
                        camera->properties,
                        properties,
                        reason)) {
                    appendWarning(
                        documentWarning_,
                        "Skipped " + nodeDescription +
                            " camera override: " + reason + '.');
                } else if (!cameraPropertiesNearlyEqualForDocument(
                               camera->properties,
                               properties) &&
                    !Scene::setObjectCameraProperties(object.entity(), properties)) {
                    appendWarning(
                        documentWarning_,
                        "Skipped " + nodeDescription +
                            " camera override because its values are unsupported.");
                }
            }
        }
        if (version >= 3 && overrideValue.contains("light")) {
            recognizedOverride = true;
            const LightComponent* light = object.tryGetComponent<LightComponent>();
            if (light == nullptr) {
                appendWarning(
                    documentWarning_,
                    "Skipped " + nodeDescription +
                        " light override because the source node has no light.");
            } else {
                LightProperties properties;
                std::string reason;
                if (!parseLightProperties(
                        overrideValue["light"],
                        light->properties,
                        properties,
                        reason)) {
                    appendWarning(
                        documentWarning_,
                        "Skipped " + nodeDescription +
                            " light override: " + reason + '.');
                } else if (!lightPropertiesNearlyEqualForDocument(
                               light->properties,
                               properties) &&
                    !Scene::setObjectLightProperties(object.entity(), properties)) {
                    appendWarning(
                        documentWarning_,
                        "Skipped " + nodeDescription +
                            " light override because its values are unsupported.");
                }
            }
        }
        if (!recognizedOverride) {
            appendWarning(
                documentWarning_,
                "Ignored " + nodeDescription +
                    " override because it has no supported properties.");
        }
    }
    if (document.contains("materials")) {
        if (!document["materials"].is_array()) {
            appendWarning(documentWarning_, "Ignored a non-array materials field.");
        } else {
            std::unordered_set<int32_t> overriddenMaterials;
            for (const auto& overrideValue : document["materials"]) {
                if (!overrideValue.is_object() || !overrideValue.contains("sourceId") ||
                    !overrideValue["sourceId"].is_string() || !overrideValue.contains("materialIndex") ||
                    !overrideValue["materialIndex"].is_number_integer() ||
                    !overrideValue.contains("sourceName") || !overrideValue["sourceName"].is_string() ||
                    (!overrideValue.contains("properties") && !overrideValue.contains("materialAsset"))) {
                    appendWarning(documentWarning_, "Skipped a material override with incomplete source identity or properties.");
                    continue;
                }
                const auto& indexValue = overrideValue["materialIndex"];
                const uint64_t sourceIndex = indexValue.is_number_unsigned()
                    ? indexValue.get<uint64_t>()
                    : (indexValue.get<int64_t>() < 0 ? UINT64_MAX : static_cast<uint64_t>(indexValue.get<int64_t>()));
                const int32_t index = sourceIndex <= INT32_MAX
                    ? materialIndexForSource(overrideValue["sourceId"].get<std::string>(), static_cast<int32_t>(sourceIndex))
                    : kInvalidSceneIndex;
                if (index < 0 || materials()[static_cast<size_t>(index)].name !=
                        overrideValue["sourceName"].get<std::string>()) {
                    appendWarning(documentWarning_, "Skipped a material override because its source identity or sourceName changed.");
                    continue;
                }
                if (overriddenMaterials.contains(index)) {
                    appendWarning(documentWarning_, "Skipped a duplicate material override.");
                    continue;
                }
                const auto overrideProps = overrideValue.value("properties", nlohmann::json::object());
                std::string reason;
                if (overrideValue.contains("materialAsset")) {
                    const auto& binding = overrideValue["materialAsset"];
                    if (!binding.is_object() || !binding.contains("uri") || !binding["uri"].is_string() ||
                        !binding.contains("root") || !binding["root"].is_string()) {
                        appendWarning(documentWarning_, "Skipped invalid materialAsset binding.");
                        continue;
                    }
                    auto root = io::pathFromUtf8(binding["root"].get_ref<const std::string&>());
                    if (root.is_relative()) { root = path.parent_path() / root; }
                    // Dry-run resolve and lower into a scratch material so malformed local overrides
                    // are rejected against the true asset baseline before setMaterialAsset mutates state.
                    material::MaterialAssetLibrary library(root);
                    material::ResolvedMaterialInstance resolved;
                    RenderMaterial check = materials()[static_cast<size_t>(index)];
                    if (!library.resolve(binding["uri"].get<std::string>(), resolved, reason) ||
                        !material::lowerMaterialInstance(resolved, [](std::string_view) -> int32_t { return 0; }, check, reason)) {
                        appendWarning(documentWarning_, "Skipped material asset: " + reason);
                        continue;
                    }
                    if (!parseMaterialProperties(overrideProps, check, reason)) {
                        appendWarning(documentWarning_, "Skipped material override: " + reason);
                        continue;
                    }
                    if (!setMaterialAsset(index, binding["uri"].get<std::string>(), root, reason)) {
                        appendWarning(documentWarning_, "Skipped material asset: " + reason);
                        continue;
                    }
                    RenderMaterial properties = materials()[static_cast<size_t>(index)];
                    if (!parseMaterialProperties(overrideProps, properties, reason)) {
                        appendWarning(documentWarning_, "Skipped material '" + properties.name + "': " + reason + '.');
                        continue;
                    }
                    (void)Scene::setMaterialProperties(index, properties);
                } else {
                    RenderMaterial properties = materials()[static_cast<size_t>(index)];
                    if (!parseMaterialProperties(overrideProps, properties, reason)) {
                        appendWarning(documentWarning_, "Skipped material override: " + reason);
                        continue;
                    }
                    (void)Scene::setMaterialProperties(index, properties);
                }
                overriddenMaterials.insert(index);
            }
        }
    }
    if (version >= 2 && document.contains("world") && document["world"].contains("decals")) {
        const auto& values = document["world"]["decals"];
        std::string reason;
        if (!loadDecals(*this, values, path.parent_path(), reason)) {
            documentWarning_ = std::move(reason);
            return false;
        }
        for (const auto& value : values) {
            const auto id = value["id"].get<uint32_t>();
            SceneGraphPresentation presentation;
            if (const auto name = value.find("name"); name != value.end()) {
                if (name->is_string()) {
                    presentation.name = name->get<std::string>();
                } else {
                    appendWarning(documentWarning_, "Skipped invalid name for decal " + std::to_string(id) + '.');
                }
            }
            if (const auto parent = value.find("sceneGraphParent"); parent != value.end()) {
                if (!parent->is_object() || !parent->contains("sourceId") || !(*parent)["sourceId"].is_string() ||
                    (*parent)["sourceId"].get_ref<const std::string&>().empty() || !parent->contains("nodeIndex") ||
                    !readInteger((*parent)["nodeIndex"], presentation.parentNodeIndex) || presentation.parentNodeIndex < 0) {
                    appendWarning(documentWarning_, "Skipped invalid Scene Graph parent for decal " + std::to_string(id) + '.');
                } else {
                    presentation.parentSourceId = (*parent)["sourceId"].get<std::string>();
                    presentation.parent = objectForSourceNode(presentation.parentSourceId, presentation.parentNodeIndex).entity();
                    if (presentation.parent == kNullSceneEntity) {
                        appendWarning(documentWarning_, "Scene Graph parent is unavailable for decal " + std::to_string(id) + '.');
                    }
                }
            }
            if (!presentation.name.empty() || !presentation.parentSourceId.empty()) {
                decalPresentations_.emplace(id, std::move(presentation));
            }
        }
    }
    if (document.contains("world") && document["world"].contains("grooms")) {
        std::string reason;
        if (!loadGrooms(*this, document["world"]["grooms"], path.parent_path(), reason)) {
            documentWarning_ = std::move(reason);
            return false;
        }
    }
    if (document.contains("world") && document["world"].contains("shellFurs")) {
        std::string reason;
        if (!loadShellFurs(*this, document["world"]["shellFurs"], path.parent_path(), reason)) {
            documentWarning_ = std::move(reason);
            return false;
        }
    }
    if (legacySun) {
        auto& sun = worldEnvironment_->sun;
        sun.direction = legacySun->direction;
        sun.color = legacySun->properties.color;
        sun.illuminance = static_cast<float>(lightIntensitySI("directional", legacySun->properties.intensityUnit,
            legacySun->properties.intensity));
        sun.enabled = legacySun->enabled;
        if (legacySun->imported) {
            const auto& binding = *legacySun->imported;
            const auto object = objectForSourceNode(binding.sourceId, binding.sourceNodeIndex);
            if (object) {
                if (const auto* transform = object.tryGetComponent<TransformComponent>()) {
                    sun.direction = lightDirection(lightVector(transform->worldMatrix, binding.localDirection));
                }
                if (const auto* visibility = object.tryGetComponent<VisibilityComponent>()) {
                    sun.enabled = sun.enabled && visibility->worldVisible;
                }
            } else {
                sun.enabled = false;
                appendWarning(documentWarning_, "Migrated Sun has no matching imported source node and remains disabled.");
            }
        }
        appendWarning(documentWarning_, "Migrated legacy directional light '" + legacySun->name +
            "' to world.environment.sun; save the document to persist this migration.");
    }
    if (!environment::validWorldEnvironment((*worldEnvironment_))) {
        documentWarning_ = "Invalid world.environment: active physical clouds must fit inside the atmosphere shell and voxel bounds inside the cloud layer.";
        return false;
    }
    if (document.contains("terrain") || document.contains("terrainPlacements")) {
        const auto terrain = document.find("terrain");
        if (compositionDocument_ || terrain == document.end() || !terrain->is_object() ||
            !terrain->contains("heightField") || !terrain->at("heightField").is_string() ||
            terrain->at("heightField").get_ref<const std::string&>().empty()) {
            documentWarning_ = "Terrain settings require a world-aligned heightfield in a single-source scene.";
            return false;
        }
        float clearance = 0.0f;
        if (const auto value = terrain->find("cameraClearance"); value != terrain->end()) {
            if (!value->is_number()) {
                documentWarning_ = "Terrain camera clearance must be finite and nonnegative.";
                return false;
            }
            clearance = value->get<float>();
            if (!std::isfinite(clearance) || clearance < 0.0f) {
                documentWarning_ = "Terrain camera clearance must be finite and nonnegative.";
                return false;
            }
        }
        std::array<std::string, 2> prototypes;
        const auto values = document.find("terrainPlacements");
        if (values != document.end() ||
            terrain->contains(kTerrainPrototypeKeys[0]) || terrain->contains(kTerrainPrototypeKeys[1])) {
            for (size_t kind = 0; kind < prototypes.size(); ++kind) {
                const auto name = terrain->find(kTerrainPrototypeKeys[kind]);
                if (name == terrain->end() || !name->is_string() || name->get_ref<const std::string&>().empty()) {
                    documentWarning_ = std::string("Missing terrain prototype name: ") + kTerrainPrototypeKeys[kind];
                    return false;
                }
                prototypes[kind] = name->get<std::string>();
            }
        }
        std::vector<TerrainPlacement> placements;
        if (values != document.end() && !readTerrainPlacements(*values, placements)) {
            documentWarning_ = "Invalid terrain placement IDs, kinds, or world XZ anchors.";
            return false;
        }
        const auto heightPath = path.parent_path() / io::pathFromUtf8(terrain->at("heightField").get_ref<const std::string&>());
        if (!loadTerrain(heightPath, std::move(prototypes), std::move(placements))) {
            return false;
        }
        terrainCameraClearance_ = clearance;
    }
    sidecarLoaded_ = true;
    return true;
}

bool SceneDocument::loadTerrain(const std::filesystem::path& heightField, std::array<std::string, 2> prototypes,
    std::vector<TerrainPlacement> placements)
{
    heightFieldPath_ = normalizedPath(heightField);
    std::string error;
    heightField_ = TerrainHeightField::load(heightFieldPath_, error);
    if (!heightField_) {
        documentWarning_ = "Could not load terrain heightfield: " + error;
        return false;
    }
    terrainSourceNodeCount_ = nodes().size();
    if (prototypes.front().empty()) { return true; }
    for (size_t kind = 0; kind < terrainPrototypes_.size(); ++kind) {
        for (size_t index = 0; index < terrainSourceNodeCount_; ++index) {
            if (nodes()[index].name != prototypes[kind]) { continue; }
            const auto object = objectForNode(static_cast<int32_t>(index));
            const auto* mesh = object.tryGetComponent<MeshComponent>();
            if (terrainPrototypes_[kind] != kNullSceneEntity || nodes()[index].visible ||
                mesh == nullptr || mesh->renderNodeIndices.empty()) {
                documentWarning_ = "Invalid or ambiguous terrain prototype: " + prototypes[kind];
                return false;
            }
            terrainPrototypes_[kind] = object.entity();
        }
        if (terrainPrototypes_[kind] == kNullSceneEntity) {
            documentWarning_ = "Missing terrain prototype: " + prototypes[kind];
            return false;
        }
    }
    terrainPrototypeNames_ = std::move(prototypes);
    for (auto& placement : placements) {
        const auto surface = heightField_->sample(placement.worldX, placement.worldZ);
        if (!surface) {
            appendWarning(documentWarning_, "Terrain placement " + std::to_string(placement.id) + " is outside the imported heightfield.");
            continue;
        }
        placement.object = instantiateTerrainPlacement(placement, *surface);
        if (placement.object == kNullSceneEntity) {
            documentWarning_ = "Could not restore terrain placement " + std::to_string(placement.id) + '.';
            return false;
        }
    }
    terrainPlacements_ = std::move(placements);
    return true;
}

bool SceneDocument::serializeDocument(
    const std::filesystem::path& target, std::string& contents, std::string& message) const try
{
    message.clear();
    if (!valid() || sourcePath_.empty() || documentPath_.empty()) {
        message = "No scene document is loaded.";
        return false;
    }

    const bool compositionDocument = compositionDocument_ || sources().size() > 1u;
    struct SourceNodeIdentity {
        std::string sourceId;
        int32_t nodeIndex = kInvalidSceneIndex;
    };
    std::vector<SourceNodeIdentity> sourceNodeIdentities(nodes().size());
    if (compositionDocument) {
        for (size_t nodeIndex = 0; nodeIndex < nodes().size(); ++nodeIndex) {
            const SourceNodeComponent* component = objectForNode(
                static_cast<int32_t>(nodeIndex)).tryGetComponent<SourceNodeComponent>();
            if (component == nullptr || component->nodeIndex != static_cast<int32_t>(nodeIndex) ||
                component->sourceId.empty() || component->sourceNodeIndex < 0) {
                message = "Composite scene node mapping is invalid for node " +
                    std::to_string(nodeIndex) + '.';
                return false;
            }
            sourceNodeIdentities[nodeIndex] = {
                .sourceId = component->sourceId,
                .nodeIndex = component->sourceNodeIndex,
            };
        }
    }

    nlohmann::json nodeOverrides = nlohmann::json::array();
    const size_t authoredNodeCount = supportsTerrainPlacement() ? terrainSourceNodeCount_ : nodes().size();
    for (size_t nodeIndex = 0; nodeIndex < authoredNodeCount; ++nodeIndex) {
        const SceneNode& node = nodes()[nodeIndex];
        nlohmann::json nodeOverride;
        bool hasOverride = false;
        if (!matrixNearlyEqual(node.localMatrix, node.authoredLocalMatrix)) {
            nodeOverride["localMatrix"] = serializeMatrix(node.localMatrix);
            hasOverride = true;
        }

        const ConstSceneObject object = objectForNode(static_cast<int32_t>(nodeIndex));
        if (const MeshComponent* mesh = object.tryGetComponent<MeshComponent>()) {
            for (const int32_t renderNodeIndex : mesh->renderNodeIndices) {
                const auto& instance = renderNodes()[static_cast<size_t>(renderNodeIndex)];
                if (instance.localTransform == float4x4::Identity()) {
                    continue;
                }
                const auto& primitive = renderPrimitives()[static_cast<size_t>(instance.renderPrimitiveIndex)];
                nlohmann::json primitiveOverride{
                    {"primitiveIndex", primitive.primitiveIndex},
                    {"primitiveName", primitive.name},
                };
                const float3& offset = instance.localOffset;
                float4x4 translation;
                translation.SetupByTranslation(offset);
                if (instance.localTransform == translation) {
                    primitiveOverride["offset"] = {offset.x, offset.y, offset.z};
                    nodeOverride["primitiveOffsets"].push_back(std::move(primitiveOverride));
                } else {
                    primitiveOverride["localMatrix"] = serializeMatrix(instance.localTransform);
                    nodeOverride["primitiveTransforms"].push_back(std::move(primitiveOverride));
                }
                hasOverride = true;
            }
        }
        if (const CameraComponent* camera = object.tryGetComponent<CameraComponent>();
            camera != nullptr && !cameraPropertiesNearlyEqualForDocument(
                camera->properties,
                camera->authoredProperties)) {
            nodeOverride["camera"] = serializeCameraProperties(camera->properties);
            hasOverride = true;
        }
        if (const LightComponent* light = object.tryGetComponent<LightComponent>();
            light != nullptr && light->properties.type != "directional" && !lightPropertiesNearlyEqualForDocument(
                light->properties,
                light->authoredProperties)) {
            nodeOverride["light"] = serializeLightProperties(light->properties);
            hasOverride = true;
        }
        if (hasOverride) {
            if (compositionDocument) {
                const SourceNodeIdentity& identity = sourceNodeIdentities[nodeIndex];
                if (identity.sourceId.empty() || identity.nodeIndex < 0) {
                    message = "Composite scene node has no stable source identity: " + node.name;
                    return false;
                }
                nodeOverride["sourceId"] = identity.sourceId;
                nodeOverride["nodeIndex"] = identity.nodeIndex;
            } else {
                nodeOverride["nodeIndex"] = nodeIndex;
            }
            nodeOverride["sourceName"] = node.name;
            nodeOverrides.push_back(std::move(nodeOverride));
        }
    }

    std::filesystem::path serializedEnvironmentPath = environment_.path;
    if (!serializedEnvironmentPath.empty()) {
        std::error_code environmentRelativeError;
        const std::filesystem::path relativeEnvironment = std::filesystem::relative(
            serializedEnvironmentPath,
            target.parent_path(),
            environmentRelativeError);
        if (!environmentRelativeError && !relativeEnvironment.empty()) {
            serializedEnvironmentPath = relativeEnvironment;
        }
    }

    nlohmann::json document;
    if (compositionDocument) {
        nlohmann::json serializedSources = nlohmann::json::array();
        for (const SceneSourceDesc& source : sources()) {
            std::error_code relativeError;
            std::filesystem::path serializedPath = std::filesystem::relative(
                source.path,
                target.parent_path(),
                relativeError);
            if (relativeError || serializedPath.empty()) {
                serializedPath = source.path;
            }
            serializedSources.push_back(nlohmann::json{
                {"id", source.id},
                {"path", io::pathUtf8(serializedPath)},
                {"mountMatrix", serializeMatrix(source.mountMatrix)},
                {"enabled", source.enabled},
            });
        }
        document["version"] = kSceneDocumentVersion;
        document["sources"] = std::move(serializedSources);
    } else {
        std::error_code relativeError;
        std::filesystem::path relativeSource = std::filesystem::relative(
            sourcePath_,
            target.parent_path(),
            relativeError);
        if (relativeError || relativeSource.empty()) {
            relativeSource = sourcePath_;
        }
        document["version"] = kSingleSourceSceneDocumentVersion;
        document["source"] = io::pathUtf8(relativeSource);
        document["sceneIndex"] = sceneIndex();
    }
    document["nodes"] = std::move(nodeOverrides);
    nlohmann::json materialOverrides = nlohmann::json::array();
    if (importedMaterials_.size() != materials().size()) {
        message = "Scene material source snapshot is unavailable.";
        return false;
    }
    for (size_t index = 0; index < materials().size(); ++index) {
        const RenderMaterial& material = materials()[index];
        const auto binding = materialAssets_.find(static_cast<int32_t>(index));
        if (binding == materialAssets_.end() && materialPropertiesEqual(material, importedMaterials_[index])) { continue; }
        const SceneMaterialSource source = materialSource(static_cast<int32_t>(index));
        if (source.sourceId.empty() || source.materialIndex < 0) {
            message = "Scene material has no stable source identity: " + material.name;
            return false;
        }
        materialOverrides.push_back(nlohmann::json{
            {"sourceId", source.sourceId}, {"materialIndex", source.materialIndex},
            {"sourceName", material.name}, {"properties", serializeMaterialProperties(material)},
        });
        if (binding != materialAssets_.end()) {
            auto& saved = materialOverrides.back();
            const auto baseline = serializeMaterialProperties(binding->second.resolved);
            for (const auto& [name, value] : baseline.items()) {
                if (!binding->second.ownsValueProgram && (name == "valueProgram" || name == "materialGraphSource" || name == "valueParameters" || name == "valueParameterMetadata")) { continue; }
                if (name == "featurePolicies" && saved["properties"].contains(name)) {
                    auto& policies = saved["properties"][name];
                    for (const auto& [feature, policy] : value.items()) {
                        if (policies.contains(feature) && policies[feature] == policy) { policies.erase(feature); }
                    }
                    if (policies.empty()) { saved["properties"].erase(name); }
                }
                if (saved["properties"].contains(name) && saved["properties"][name] == value) { saved["properties"].erase(name); }
            }
            std::error_code relativeError;
            auto root = std::filesystem::relative(binding->second.root, target.parent_path(), relativeError);
            if (relativeError || root.empty()) { root = binding->second.root; }
            saved["materialAsset"] = {{"uri", binding->second.uri}, {"root", io::pathUtf8(root)}};
        }
    }
    document["materials"] = std::move(materialOverrides);
    const auto writePresentation = [&](nlohmann::json& value, WorldItemId item) {
        const auto presentation = worldItemPresentations_.find({item.type, item.id});
        if (presentation == worldItemPresentations_.end()) { return; }
        const auto& metadata = presentation->second;
        if (!metadata.name.empty()) { value["name"] = metadata.name; }
        if (!metadata.parentSourceId.empty()) {
            value["sceneGraphParent"] = {{"sourceId", metadata.parentSourceId}, {"nodeIndex", metadata.parentNodeIndex}};
        }
    };
    nlohmann::json serializedLights = nlohmann::json::array();
    for (const PunctualLight& light : lighting().lights) {
        nlohmann::json value = serializeLightProperties(light.properties);
        value["name"] = light.name;
        value["enabled"] = light.enabled;
        value["position"] = {light.position.x, light.position.y, light.position.z};
        value["direction"] = {light.direction.x, light.direction.y, light.direction.z};
        if (light.iesProfile) {
            const auto& path = light.iesProfile->sourcePath;
            std::error_code error;
            const auto relative = std::filesystem::relative(path, target.parent_path(), error);
            value["iesProfile"] = io::pathUtf8(error || relative.empty() ? path : relative);
            if (light.iesRollDegrees != 0.0f) { value["iesRollDegrees"] = light.iesRollDegrees; }
            if (light.useIESIntensity) { value["useIESIntensity"] = true; }
        }
        if (light.imported) { value["source"] = serializeImportedSource(*light.imported, true); }
        else { writePresentation(value, {WorldItemType::PunctualLight, light.stableId}); }
        serializedLights.push_back(std::move(value));
    }
    nlohmann::json serializedRectLights = nlohmann::json::array();
    for (const RectLight& light : lighting().rectLights) {
        auto value = serializeRectLight(light);
        writePresentation(value, {WorldItemType::RectLight, light.stableId});
        serializedRectLights.push_back(std::move(value));
    }
    nlohmann::json serializedImportedSources = nlohmann::json::array();
    for (const auto& source : importedLightSources_) {
        serializedImportedSources.push_back(serializeImportedSource(source, false));
    }
    document["world"] = {
        {"lighting", {
            {"exposureEV100", lighting_->exposureEV100},
            {"autoExposure", {
                {"enabled", lighting_->autoExposure.enabled},
                {"minEV100", lighting_->autoExposure.minEV100}, {"maxEV100", lighting_->autoExposure.maxEV100},
                {"compensation", lighting_->autoExposure.compensation},
                {"lowPercent", lighting_->autoExposure.lowPercent}, {"highPercent", lighting_->autoExposure.highPercent},
                {"histogramMinEV100", lighting_->autoExposure.histogramMinEV100},
                {"histogramMaxEV100", lighting_->autoExposure.histogramMaxEV100},
                {"speedUp", lighting_->autoExposure.speedUp}, {"speedDown", lighting_->autoExposure.speedDown},
                {"transitionDistance", lighting_->autoExposure.transitionDistance},
            }},
            {"lights", std::move(serializedLights)},
            {"rectLights", std::move(serializedRectLights)},
            {"importedSources", std::move(serializedImportedSources)},
        }},
        {"environment", {
            {"source", worldEnvironment_->source == environment::EnvironmentSource::PhysicalAtmosphere
                ? "physicalAtmosphere" : "hdri"},
            {"atmosphere", serializeAtmosphere(worldEnvironment_->atmosphere)},
            {"time", serializeEnvironmentTime(worldEnvironment_->time)},
            {"astronomy", serializeAstronomy(worldEnvironment_->astronomy)},
            {"weather", serializeWeather(worldEnvironment_->weather)},
            {"sun", serializeCelestialLight(worldEnvironment_->sun)},
            {"moon", serializeCelestialLight(worldEnvironment_->moon)},
            {"enabled", environment_.enabled},
            {"path", io::pathUtf8(serializedEnvironmentPath)},
            {"intensity", environment_.intensity},
            {"rotationDegrees", environment_.rotationDegrees},
            {"visible", environment_.visible},
        }},
    };
    if (!(worldEnvironment_->volumetricFog == environment::VolumetricFogState{})) {
        const auto& fog = worldEnvironment_->volumetricFog;
        auto value = serializeVolumetricFog(fog);
        for (size_t index = 0; index < fog.localVolumes.size(); ++index) {
            writePresentation(value["localVolumes"][index], {WorldItemType::LocalFogVolume, fog.localVolumes[index].stableId});
        }
        document["world"]["environment"]["volumetricFog"] = std::move(value);
    }
    if (!decals().empty()) {
        auto values = serializeDecals(*this, target.parent_path());
        for (auto& value : values) {
            const auto presentation = decalPresentations_.find(value["id"].get<uint32_t>());
            if (presentation == decalPresentations_.end()) { continue; }
            const auto& metadata = presentation->second;
            if (!metadata.name.empty()) { value["name"] = metadata.name; }
            if (!metadata.parentSourceId.empty()) {
                value["sceneGraphParent"] = {{"sourceId", metadata.parentSourceId}, {"nodeIndex", metadata.parentNodeIndex}};
            }
        }
        document["world"]["decals"] = std::move(values);
    }
    if (!groomInstances().empty()) {
        document["world"]["grooms"] = serializeGrooms(*this, target.parent_path());
    }
    if (!shellFurInstances().empty()) {
        document["world"]["shellFurs"] = serializeShellFurs(*this, target.parent_path());
    }
    if (environment_.hasExplicitSourceColorSpace()) {
        document["world"]["environment"]["colorSpace"] = render::colorSpaceName(environment_.sourceColorSpace);
    }
    if (realtimeGI_) {
        document["world"]["realtimeGI"] = serializeRealtimeGI(*realtimeGI_, target.parent_path());
    }
    if (heightField_) {
        std::error_code relativeError;
        const auto relativeHeightPath = std::filesystem::relative(heightFieldPath_, target.parent_path(), relativeError);
        document["terrain"]["heightField"] = io::pathUtf8(relativeError || relativeHeightPath.empty() ? heightFieldPath_ : relativeHeightPath);
        if (terrainCameraClearance_ > 0.0f) { document["terrain"]["cameraClearance"] = terrainCameraClearance_; }
    }
    if (supportsTerrainPlacement()) {
        for (size_t kind = 0; kind < terrainPrototypeNames_.size(); ++kind) {
            document["terrain"][kTerrainPrototypeKeys[kind]] = terrainPrototypeNames_[kind];
        }
        auto placements = nlohmann::json::array();
        for (const auto& placement : terrainPlacements_) {
            if (!placement.enabled) { continue; }
            placements.push_back({{"id", placement.id}, {"kind", kTerrainKindNames[static_cast<size_t>(placement.kind)]},
                {"xz", {placement.worldX, placement.worldZ}}});
        }
        document["terrainPlacements"] = std::move(placements);
    }
    contents = document.dump(2) + '\n';
    return true;
} catch (const std::exception& e) {
    message = "Cannot serialize scene document " + io::pathUtf8(target) + ": " + e.what();
    return false;
}

// Summarize the two snapshots used by the failed conditional write. Never
// re-open the path to describe a different revision or parse it each UI frame.
static std::string describeDiskChange(const io::DocumentText& expected, const io::DocumentText& disk)
{
    if (!disk) { return "The scene file was deleted."; }
    using Json = nlohmann::json;
    const auto current = Json::parse(*disk, nullptr, false);
    if (current.is_discarded()) { return "The disk version is not valid JSON."; }
    if (!expected) { return "Another writer created a scene file here."; }
    const auto previous = Json::parse(*expected, nullptr, false);
    if (previous.is_discarded()) { return "The previously invalid JSON has changed."; }
    const auto changes = Json::diff(previous, current);
    if (changes.empty()) { return "File contents changed, with no change to the parsed JSON."; }
    std::string summary = "Changes on disk (" + std::to_string(changes.size()) + ")";
    for (size_t i = 0; i < std::min<size_t>(changes.size(), 3); ++i) {
        const auto& change = changes[i];
        summary += "\n" + change.at("op").get<std::string>() + " " + change.at("path").get<std::string>();
        const auto value = change.find("value");
        if (value != change.end() && value->is_number_float()) {
            summary += std::format(" = {:.7g}", value->get<double>());
        } else if (value != change.end() && (value->is_number_integer() || value->is_boolean())) {
            summary += " = " + value->dump();
        }
    }
    if (changes.size() > 3) { summary += "\n..."; }
    return summary;
}

bool SceneDocument::save(std::string& message, SaveMode mode, bool* wroteFile)
{
    if (wroteFile) { *wroteFile = false; }
    if (mode == SaveMode::ReplaceConflictingVersion && !saveConflict_) {
        message = "No conflicting scene version to replace.";
        return false;
    }
    std::string contents;
    if (!serializeDocument(documentPath_, contents, message)) { return false; }

    // A confirmation applies only to the version shown to the user. A third
    // writer between the prompt and the click must prompt again.
    const auto& expected = mode == SaveMode::ReplaceConflictingVersion
        ? saveConflict_->diskText : savedDocumentText_;
    SaveConflict conflict;
    const auto result = io::writeDocument(documentPath_, contents, message, &expected, &conflict.diskText);
    if (result == io::DocumentWrite::Conflict) {
        conflict.description = describeDiskChange(expected, conflict.diskText);
        saveConflict_ = std::move(conflict);
        if (mode == SaveMode::ReplaceConflictingVersion) {
            message = "The disk version changed again. Review it before replacing it.";
        }
    }
    if (result != io::DocumentWrite::Saved) { return false; }

    if (wroteFile) { *wroteFile = !expected || *expected != contents; }
    saveConflict_.reset();
    savedDocumentText_ = std::move(contents);
    sidecarLoaded_ = true;
    hasEnvironmentSettings_ = true;
    compositionDocument_ = compositionDocument_ || sources().size() > 1u;
    dirty_ = false;
    message = "Saved scene document: " + io::pathUtf8(documentPath_);
    return true;
}

bool SceneDocument::saveCopy(const std::filesystem::path& path, std::string& message) const
{
    if (normalizedPath(path) == documentPath_) {
        message = "Choose a different filename to keep the original scene.";
        return false;
    }
    if (!isSceneDocumentPath(path)) {
        message = "A scene copy requires a .metallic_scene.json filename.";
        return false;
    }
    std::string contents;
    if (!serializeDocument(path, contents, message)) { return false; }
    const io::DocumentText missing;
    if (io::writeDocument(path, contents, message, &missing) != io::DocumentWrite::Saved) { return false; }
    message = "Saved scene copy: " + io::pathUtf8(path);
    return true;
}

bool SceneDocument::revert(std::string& message)
{
    std::error_code existsError;
    const bool documentExists = !documentPath_.empty() &&
        std::filesystem::exists(documentPath_, existsError);
    if (existsError) {
        message = "Cannot check scene document " + io::pathUtf8(documentPath_) +
            " (error " + std::to_string(existsError.value()) + ")";
        return false;
    }
    const std::filesystem::path path = documentExists ? documentPath_ : sourcePath_;
    if (path.empty()) {
        message = "Scene document has no source to reload.";
        return false;
    }

    SceneDocument reverted;
    if (!(hasStreamGeometry() ? reverted.loadStreamMetadata(path) : reverted.load(path))) {
        message = reverted.documentWarning().empty()
            ? reverted.lastLoadResult().error
            : reverted.documentWarning();
        return false;
    }
    *this = std::move(reverted);
    message = "Reloaded scene document: " + io::pathUtf8(path);
    return true;
}

} // namespace metallic::scene
