#include "Editor/EditorApplicationInternal.h"
#include "Runtime/Environment/PhysicalEnvironmentPresets.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Scene/IESProfile.h"
#include "Runtime/Scene/PhysicalLightPresets.h"
#include "imgui_internal.h"
#include "ImGuizmo.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace metallic {

using namespace editor_app_detail;

namespace editor_app_detail {

bool drawCloudControls(environment::WeatherState& weather, const environment::AtmosphereState& atmosphere)
{
    bool changed = false;
    changed |= ImGui::Checkbox("Volumetric clouds", &weather.cloudEnabled);
    const float maximumCloudAltitude = atmosphere.topRadiusKm - atmosphere.bottomRadiusKm;
    const float maximumCloudBase = std::nextafter(maximumCloudAltitude, 0.0f);
    changed |= ImGui::SliderFloat("Coverage", &weather.cloudCoverage, 0.0f, 1.0f, "%.3f");
    changed |= ImGui::DragFloat("Cloud density", &weather.cloudDensity, 0.01f,
        0.0f, 100.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::DragFloat("Cloud base (km)", &weather.cloudBaseAltitudeKm,
            0.01f, 0.0f, maximumCloudBase, "%.3f", ImGuiSliderFlags_AlwaysClamp)) {
        weather.cloudTopAltitudeKm = std::clamp(weather.cloudTopAltitudeKm,
            std::nextafter(weather.cloudBaseAltitudeKm, maximumCloudAltitude), maximumCloudAltitude);
        changed = true;
    }
    const float minimumCloudTop = std::nextafter(
        std::clamp(weather.cloudBaseAltitudeKm, 0.0f, maximumCloudBase), maximumCloudAltitude);
    changed |= ImGui::DragFloat("Cloud top (km)", &weather.cloudTopAltitudeKm,
        0.01f, minimumCloudTop, maximumCloudAltitude,
        "%.3f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Text("Atmosphere height: %.3f km; active clouds must fit inside it.", maximumCloudAltitude);
    changed |= ImGui::DragFloat("Cloud extinction (km^-1)", &weather.cloudExtinctionPerKm,
        0.1f, 0.0f, 1000.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Horizontal cloud pattern size (km)", &weather.cloudPatternWorldSizeKm,
        0.01f, environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Vertical cloud noise size (km)", &weather.cloudVerticalNoiseWorldSizeKm,
        std::max(0.001f, weather.cloudVerticalNoiseWorldSizeKm * 0.005f),
        environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::SmallButton("Match horizontal size")) {
        weather.cloudVerticalNoiseWorldSizeKm = weather.cloudPatternWorldSizeKm;
        changed = true;
    }
    bool separateCloudDetail = weather.cloudDetailWorldSizeKm > 0.0f;
    if (ImGui::Checkbox("Separate cloud detail", &separateCloudDetail)) {
        // Start at the horizontal fine-noise period of the original material.
        weather.cloudDetailWorldSizeKm = separateCloudDetail
            ? std::max(environment::kMinCloudLayoutKm, weather.cloudPatternWorldSizeKm / 60.0f)
            : 0.0f;
        changed = true;
    }
    if (separateCloudDetail) {
        changed |= ImGui::DragFloat("Cloud detail period (km)", &weather.cloudDetailWorldSizeKm,
            std::max(0.001f, weather.cloudDetailWorldSizeKm * 0.005f),
            environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::SliderFloat("Cloud detail erosion", &weather.cloudDetailErosion,
            0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    } else {
        changed |= ImGui::SliderFloat("Cloud warp strength", &weather.cloudWarpStrength,
            0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Cloud warp detail scale", &weather.cloudWarpDetailScale,
            0.01f, 0.25f, 8.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
    }
    changed |= ImGui::DragFloat2("Cloud position offset X/Z (km)", &weather.cloudPatternOffsetKm.x,
        0.001f, -environment::kMaxCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Cloud shadow half-width (km)", &weather.cloudShadowExtentKm,
        0.01f, environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Wind (m/real second)", &weather.windSpeed,
        0.1f, 0.0f, 1000.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    float windDirection[] = {weather.windDirection.x, weather.windDirection.y};
    if (ImGui::DragFloat2("Wind direction (east/north)", windDirection, 0.01f)) {
        weather.windDirection = float2(windDirection[0], windDirection[1]);
        changed = true;
    }
    changed |= ImGui::InputScalar("Cloud noise seed", ImGuiDataType_U32, &weather.noiseSeed);
    ImGui::TextUnformatted("Clock pause freezes astronomy; zero wind freezes cloud drift.");
    return changed;
}

bool drawCelestialLightControls(
    environment::CelestialLight& light,
    const environment::CelestialLight& evaluatedLight,
    const environment::AtmosphereState& atmosphere,
    environment::EnvironmentSource source,
    bool isMoon,
    bool automaticCelestial)
{
    bool changed = false;
    const bool physicalAtmosphere = source == environment::EnvironmentSource::PhysicalAtmosphere;
    changed |= ImGui::Checkbox("Enabled", &light.enabled);
    if (physicalAtmosphere) {
        changed |= ImGui::Checkbox("Cast shadows on atmosphere", &light.castShadowsOnAtmosphere);
    }

    const bool automaticMoon = automaticCelestial && isMoon;
    if (automaticMoon) {
        ImGui::TextUnformatted("Moon spectrum and flux follow solar irradiance, lunar albedo and phase.");
    } else {
        const auto presets = isMoon ? environment::moonLightPresets() : environment::sunLightPresets();
        const auto* matchedPreset = environment::findMatchingCelestialLightPreset(
            light, presets, source, !automaticCelestial);
        if (ImGui::BeginCombo("Preset", matchedPreset ? matchedPreset->label : "Custom")) {
            for (const auto& preset : presets) {
                const bool selected = matchedPreset == &preset;
                if (ImGui::Selectable(preset.label, selected)) {
                    const float savedAngularRadius = light.angularRadius;
                    environment::applyCelestialLightPreset(light, preset);
                    if (automaticCelestial) {
                        light.angularRadius = savedAngularRadius;
                    }
                    changed = true;
                }
                if (preset.description && preset.description[0] != '\0') {
                    ImGui::SetItemTooltip("%s", preset.description);
                }
            }
            ImGui::EndCombo();
        }

        const auto photometric = environment::effectiveCelestialPhotometricValues(light, source);
        auto commitPhotometric = [&](float3 nextColor, float nextLux) {
            nextColor = float3(
                std::max(nextColor.x, 0.0f),
                std::max(nextColor.y, 0.0f),
                std::max(nextColor.z, 0.0f));
            const float maxLux = physicalAtmosphere
                ? environment::maxPhysicalIlluminanceForColor(nextColor)
                : 1e12f;
            nextLux = std::clamp(nextLux, 0.0f, maxLux);
            light.color = nextColor;
            light.illuminance = nextLux;
            if (physicalAtmosphere) {
                light.irradianceMode = environment::CelestialIrradianceMode::Photometric;
                light.topOfAtmosphereIrradiance = environment::celestialPhotometricToSpectrum(nextColor, nextLux);
            }
            changed = true;
        };

        float color[] = {photometric.color.x, photometric.color.y, photometric.color.z};
        if (ImGui::ColorEdit3("Linear Rec.709 color", color, ImGuiColorEditFlags_Float)) {
            commitPhotometric(float3(color[0], color[1], color[2]), photometric.illuminance);
        }

        float kelvin = environment::estimateCorrelatedColorTemperatureKelvin(photometric.color);
        if (ImGui::DragFloat("Color temperature (K)", &kelvin, 25.0f, 1800.0f, 20000.0f,
                "%.0f K", ImGuiSliderFlags_AlwaysClamp)) {
            commitPhotometric(environment::kelvinToLinearRec709(kelvin), photometric.illuminance);
        }
        ImGui::SetItemTooltip("Sets Linear Rec.709 color from a Planckian blackbody temperature (1800K - 20000K).");

        float illuminance = photometric.illuminance;
        const float maxLux = physicalAtmosphere
            ? environment::maxPhysicalIlluminanceForColor(photometric.color)
            : 1e12f;
        const float luxSpeed = illuminance < 10.0f
            ? std::max(illuminance * 0.01f, 0.001f)
            : std::max(illuminance * 0.01f, 0.1f);
        const char* luxFormat = illuminance < 100.0f ? "%.3f" : "%.1f";
        if (ImGui::DragFloat("Illuminance (lux)", &illuminance, luxSpeed, 0.0f, maxLux,
                luxFormat, ImGuiSliderFlags_AlwaysClamp)) {
            commitPhotometric(photometric.color, illuminance);
        }
        ImGui::SetItemTooltip(physicalAtmosphere
            ? "Top-of-atmosphere incident illuminance perpendicular to emission direction "
              "(matches Unreal / Unity HDRP physical directional lights). Atmospheric transmittance attenuates by elevation."
            : "Incident illuminance (lux) perpendicular to emission direction.");

        if (physicalAtmosphere) {
            const float3 effectiveTOA = environment::effectiveCelestialTopOfAtmosphereIrradiance(light);
            const float toaLux = environment::celestialSpectrumIlluminance(effectiveTOA);
            const float3 activeDirection = automaticCelestial ? evaluatedLight.direction : light.direction;
            const float seaLevelLux = environment::estimateSeaLevelIlluminance(atmosphere, effectiveTOA, activeDirection);
            if (toaLux < 10.0f) {
                ImGui::TextDisabled("Effective TOA: %.3f lux | Est. sea-level: %.3f lux", toaLux, seaLevelLux);
            } else {
                ImGui::TextDisabled("Effective TOA: %.1f lux | Est. sea-level: %.1f lux", toaLux, seaLevelLux);
            }
            if (light.irradianceMode == environment::CelestialIrradianceMode::Spectral) {
                ImGui::TextDisabled("Mode: Spectral TOA (editing Color/Lux switches to Photometric)");
            }
        }
    }

    ImGui::BeginDisabled(automaticCelestial);
    auto [elevationDeg, azimuthDeg] = environment::celestialElevationAzimuthFromDirection(light.direction);
    bool angleChanged = false;
    angleChanged |= ImGui::SliderFloat("Elevation (deg)", &elevationDeg, -90.0f, 90.0f, "%.2f deg");
    angleChanged |= ImGui::SliderFloat("Azimuth (deg)", &azimuthDeg, 0.0f, 360.0f, "%.2f deg");
    if (angleChanged) {
        light.direction = environment::celestialDirectionFromElevationAzimuth(elevationDeg, azimuthDeg);
        changed = true;
    }
    float radiusDegrees = light.angularRadius * 57.295779513f;
    if (ImGui::SliderFloat("Angular radius (deg)", &radiusDegrees, 0.0f, 10.0f, "%.3f deg")) {
        light.angularRadius = radiusDegrees / 57.295779513f;
        changed = true;
    }
    ImGui::EndDisabled();

    if (automaticCelestial) {
        ImGui::Text("Evaluated direction: %.4f, %.4f, %.4f", evaluatedLight.direction.x,
            evaluatedLight.direction.y, evaluatedLight.direction.z);
        ImGui::Text("Evaluated radius: %.4f deg", evaluatedLight.angularRadius * 57.295779513f);
    }

    const char* advancedLabel = physicalAtmosphere ? "Advanced (Spectral TOA)" : "Advanced";
    if (ImGui::TreeNode(advancedLabel)) {
        if (physicalAtmosphere && !automaticMoon) {
            int modeIndex = light.irradianceMode == environment::CelestialIrradianceMode::Spectral ? 1 : 0;
            if (ImGui::Combo("Irradiance mode", &modeIndex,
                    "Photometric (Lux + Color)\0Spectral TOA (680/550/440 nm)\0")) {
                const auto nextMode = modeIndex == 1
                    ? environment::CelestialIrradianceMode::Spectral
                    : environment::CelestialIrradianceMode::Photometric;
                if (nextMode != light.irradianceMode) {
                    if (nextMode == environment::CelestialIrradianceMode::Photometric) {
                        const auto derived = environment::celestialSpectrumToPhotometric(light.topOfAtmosphereIrradiance);
                        light.color = derived.color;
                        light.illuminance = derived.illuminance;
                    } else {
                        light.topOfAtmosphereIrradiance = environment::celestialPhotometricToSpectrum(
                            light.color, light.illuminance);
                    }
                    light.irradianceMode = nextMode;
                    changed = true;
                }
            }

            const float3 currentTOA = environment::effectiveCelestialTopOfAtmosphereIrradiance(light);
            float irradiance[] = {currentTOA.x, currentTOA.y, currentTOA.z};
            const float maxTOAComp = std::max({currentTOA.x, currentTOA.y, currentTOA.z});
            const float toaSpeed = std::max(maxTOAComp * 0.01f, 1e-6f);
            if (ImGui::DragFloat3("TOA irradiance (W/m2/nm)", irradiance, toaSpeed,
                    0.0f, environment::kMaxCelestialTOAIrradiance, "%.6g", ImGuiSliderFlags_AlwaysClamp)) {
                light.topOfAtmosphereIrradiance = float3(irradiance[0], irradiance[1], irradiance[2]);
                light.irradianceMode = environment::CelestialIrradianceMode::Spectral;
                const auto synced = environment::celestialSpectrumToPhotometric(light.topOfAtmosphereIrradiance);
                light.color = synced.color;
                light.illuminance = synced.illuminance;
                changed = true;
            }
            ImGui::TextDisabled("Spectral samples: 680, 550, 440 nm (W/m^2/nm)");
        }
        ImGui::BeginDisabled(automaticCelestial);
        float direction[] = {light.direction.x, light.direction.y, light.direction.z};
        if (ImGui::DragFloat3("Emission direction", direction, 0.01f)) {
            light.direction = float3(direction[0], direction[1], direction[2]);
            changed = true;
        }
        ImGui::EndDisabled();
        ImGui::TreePop();
    }
    return changed;
}

bool drawFogVolumeProperties(environment::LocalFogVolume& volume)
{
    bool changed = false;
    changed |= ImGui::Checkbox("Enabled", &volume.enabled);
    changed |= ImGui::DragFloat3("Center (m)", volume.centerMeters.data(), 0.1f);
    changed |= ImGui::DragFloat3("Rotation XYZ (deg)", volume.rotationDegrees.data(), 0.5f);
    changed |= ImGui::InputFloat("Radius (m)", &volume.radiusMeters);
    changed |= ImGui::InputFloat("Radial extinction", &volume.radialExtinction);
    changed |= ImGui::InputFloat("Height extinction", &volume.heightExtinction);
    changed |= ImGui::InputFloat("Height falloff", &volume.heightFalloff);
    changed |= ImGui::InputFloat("Unit-sphere height offset", &volume.heightOffset);
    changed |= ImGui::ColorEdit3("Albedo", volume.albedo.data(), ImGuiColorEditFlags_Float);
    changed |= ImGui::ColorEdit3("Emissive", volume.emissive.data(), ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    changed |= ImGui::SliderInt("Sort priority", &volume.sortPriority, -127, 127);
    return changed;
}

bool drawPunctualLightProperties(scene::PunctualLight& light)
{
    bool changed = false;
    auto& p = light.properties;
    if (light.imported.has_value()) {
        ImGui::TextDisabled("Imported source: %s / node %d",
            light.imported->sourceId.empty() ? "<scene>" : light.imported->sourceId.c_str(),
            light.imported->sourceNodeIndex);
        ImGui::TextWrapped("Pose follows the source hierarchy. World-space edits are stored as local offsets.");
    }
    changed |= ImGui::Checkbox("Enabled", &light.enabled);
    const bool spot = p.type == "spot";
    {
        const auto presets = spot ? scene::spotLightPresets() : scene::pointLightPresets();
        const auto* matchedPreset = scene::findMatchingPunctualLightPreset(light, presets);
        if (ImGui::BeginCombo("Preset", matchedPreset ? matchedPreset->label : "Custom")) {
            for (const auto& preset : presets) {
                const bool selected = matchedPreset == &preset;
                if (ImGui::Selectable(preset.label, selected)) {
                    scene::applyPunctualLightPreset(light, preset);
                    changed = true;
                }
                if (preset.description && preset.description[0] != '\0') {
                    ImGui::SetItemTooltip("%s", preset.description);
                }
            }
            ImGui::EndCombo();
        }
    }
    float color[] = {p.color.x, p.color.y, p.color.z};
    if (ImGui::ColorEdit3("Linear Rec.709 color", color, ImGuiColorEditFlags_Float)) {
        p.color = float3(std::max(color[0], 0.0f), std::max(color[1], 0.0f), std::max(color[2], 0.0f));
        changed = true;
    }
    float kelvin = environment::estimateCorrelatedColorTemperatureKelvin(p.color);
    if (ImGui::DragFloat("Color temperature (K)", &kelvin, 25.0f, 1800.0f, 20000.0f,
            "%.0f K", ImGuiSliderFlags_AlwaysClamp)) {
        p.color = environment::kelvinToLinearRec709(kelvin);
        changed = true;
    }
    ImGui::SetItemTooltip("Sets Linear Rec.709 color from a Planckian blackbody temperature (1800K - 20000K).");
    ImGui::BeginDisabled(light.iesProfile && light.useIESIntensity);
    scene::LightUnit unit = p.intensityUnit;
    if (ImGui::BeginCombo("Unit", scene::lightUnitName(unit))) {
        for (scene::LightUnit candidate : {scene::LightUnit::Lux, scene::LightUnit::Candela,
                 scene::LightUnit::Lumens, scene::LightUnit::EV100}) {
            if (!scene::validLightUnit(p.type, candidate)) { continue; }
            if (ImGui::Selectable(scene::lightUnitName(candidate), candidate == unit)) {
                double si = scene::lightIntensitySI(p.type, unit, p.intensity, p.innerConeAngle, p.outerConeAngle);
                // Zero cannot be represented logarithmically; keep an off light off.
                if (candidate != scene::LightUnit::EV100 || si > 0.0) {
                    p.intensity = scene::lightIntensityFromSI(p.type, candidate, si, p.innerConeAngle, p.outerConeAngle);
                    p.intensityUnit = candidate;
                    changed = true;
                }
            }
        }
        ImGui::EndCombo();
    }
    const double minIntensity = p.intensityUnit == scene::LightUnit::EV100 ? -32.0 : 0.0;
    const double maxIntensity = p.intensityUnit == scene::LightUnit::EV100 ? 38.0 : 1e12;
    const float intensitySpeed = p.intensityUnit == scene::LightUnit::EV100
        ? 0.1f
        : std::max(static_cast<float>(std::abs(p.intensity) * 0.01), 0.1f);
    changed |= ImGui::DragScalar("Intensity", ImGuiDataType_Double, &p.intensity,
        intensitySpeed, &minIntensity, &maxIntensity, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    {
        const double peakCandela = (light.iesProfile && light.useIESIntensity)
            ? double(light.iesProfile->peakCandela)
            : scene::lightIntensitySI(p.type, p.intensityUnit, p.intensity, p.innerConeAngle, p.outerConeAngle);
        if (std::isfinite(peakCandela)) {
            const double fluxLumens = scene::lightIntensityFromSI(
                p.type, scene::LightUnit::Lumens, peakCandela, p.innerConeAngle, p.outerConeAngle);
            ImGui::TextDisabled("Effective: %.1f cd | %.1f lm", peakCandela, fluxLumens);
        }
    }
    {
        float position[] = {light.position.x, light.position.y, light.position.z};
        if (ImGui::DragFloat3("Position (m)", position, 0.01f)) {
            light.position = float3(position[0], position[1], position[2]);
            changed = true;
        }
        const double minRange = 0.0;
        changed |= ImGui::DragScalar("Range (m; 0 = infinite)", ImGuiDataType_Double,
            &p.range, 0.1f, &minRange, nullptr, "%.2f");
        const double maxSourceRadius = 10000.0;
        changed |= ImGui::DragScalar("Shadow source radius (m)", ImGuiDataType_Double,
            &p.sourceRadius, 0.01f, &minRange, &maxSourceRadius, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        const double maxScattering = 65504.0;
        changed |= ImGui::DragScalar("Volumetric scattering intensity", ImGuiDataType_Double,
            &p.volumetricScatteringIntensity, 0.02f, &minRange, &maxScattering, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::Checkbox("Cast volumetric shadow", &p.castVolumetricShadow);
    }
    if (spot || light.iesProfile) {
        float direction[] = {light.direction.x, light.direction.y, light.direction.z};
        if (ImGui::DragFloat3("Emission direction", direction, 0.01f)) {
            light.direction = float3(direction[0], direction[1], direction[2]);
            changed = true;
        }
    }
    if (spot) {
        float outer = static_cast<float>(p.outerConeAngle * 57.295779513);
        float inner = static_cast<float>(p.innerConeAngle * 57.295779513);
        if (ImGui::SliderFloat("Outer cone (deg)", &outer, 0.1f, 90.0f)) {
            p.outerConeAngle = double(outer) / 57.295779513;
            p.innerConeAngle = std::min(p.innerConeAngle, p.outerConeAngle - 1e-5);
            changed = true;
        }
        if (ImGui::SliderFloat("Inner cone (deg)", &inner, 0.0f, outer - 0.001f)) {
            p.innerConeAngle = double(inner) / 57.295779513;
            changed = true;
        }
    }
    return changed;
}

bool drawRectLightProperties(scene::RectLight& light)
{
    bool changed = false;
    changed |= ImGui::Checkbox("Enabled", &light.enabled);
    {
        const auto presets = scene::rectLightPresets();
        const auto* matchedPreset = scene::findMatchingRectLightPreset(light, presets);
        if (ImGui::BeginCombo("Preset", matchedPreset ? matchedPreset->label : "Custom")) {
            for (const auto& preset : presets) {
                const bool selected = matchedPreset == &preset;
                if (ImGui::Selectable(preset.label, selected)) {
                    scene::applyRectLightPreset(light, preset);
                    changed = true;
                }
                if (preset.description && preset.description[0] != '\0') {
                    ImGui::SetItemTooltip("%s", preset.description);
                }
            }
            ImGui::EndCombo();
        }
    }
    float color[]{light.color.x, light.color.y, light.color.z};
    if (ImGui::ColorEdit3("Linear Rec.709 color", color, ImGuiColorEditFlags_Float)) {
        light.color = float3(std::max(color[0], 0.0f), std::max(color[1], 0.0f), std::max(color[2], 0.0f));
        changed = true;
    }
    float kelvin = environment::estimateCorrelatedColorTemperatureKelvin(light.color);
    if (ImGui::DragFloat("Color temperature (K)", &kelvin, 25.0f, 1800.0f, 20000.0f,
            "%.0f K", ImGuiSliderFlags_AlwaysClamp)) {
        light.color = environment::kelvinToLinearRec709(kelvin);
        changed = true;
    }
    ImGui::SetItemTooltip("Sets Linear Rec.709 color from a Planckian blackbody temperature (1800K - 20000K).");
    const float luminanceSpeed = std::max(light.luminance * 0.01f, 0.5f);
    changed |= ImGui::DragFloat("Luminance (cd/m²)", &light.luminance, luminanceSpeed, 0.0f, 1e12f,
        "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::TextDisabled("Area: %.2f m² | Luminous flux: %.0f lm",
        light.width * light.height, scene::rectLightLuminousFluxLumens(light));
    float position[]{light.position.x, light.position.y, light.position.z};
    if (ImGui::DragFloat3("Position (m)", position, 0.01f)) {
        light.position = float3(position[0], position[1], position[2]);
        changed = true;
    }
    float direction[]{light.direction.x, light.direction.y, light.direction.z};
    if (ImGui::DragFloat3("Emission direction", direction, 0.01f)) {
        light.direction = float3(direction[0], direction[1], direction[2]);
        changed = true;
    }
    changed |= ImGui::DragFloat("Width (m)", &light.width, 0.01f, 0.001f, 1e6f,
        "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Height (m)", &light.height, 0.01f, 0.001f, 1e6f,
        "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Roll (deg)", &light.rollDegrees, 0.5f);
    changed |= ImGui::DragFloat("Range (m; 0 = infinite)", &light.range, 0.1f, 0.0f, 1e6f,
        "%.2f", ImGuiSliderFlags_AlwaysClamp);
    return changed;
}

const char* worldItemTypeLabel(scene::WorldItemType type)
{
    switch (type) {
    case scene::WorldItemType::LocalFogVolume: return "Fog Volume";
    case scene::WorldItemType::PunctualLight: return "Light";
    case scene::WorldItemType::RectLight: return "Rect Light";
    }
    return "";
}


bool isCameraRuntimeSetting(const render::RenderGraphRuntimeSetting& setting)
{
    return setting.key == "camera" || setting.key.rfind("camera.", 0) == 0;
}

bool hasVisibleRuntimeSettings(
    const std::vector<render::RenderGraphRuntimeSetting>& settings,
    bool hideCameraSettings)
{
    for (const render::RenderGraphRuntimeSetting& setting : settings) {
        if (hideCameraSettings && isCameraRuntimeSetting(setting)) {
            continue;
        }
        return true;
    }
    return false;
}

const render::RenderGraphProperties* nestedProperty(
    const render::RenderGraphProperties& properties,
    std::string_view key)
{
    const render::RenderGraphProperties* current = &properties;
    size_t begin = 0;
    while (begin < key.size()) {
        const size_t dot = key.find('.', begin);
        const std::string part(key.substr(begin, dot == std::string_view::npos ? key.size() - begin : dot - begin));
        if (part.empty() || !current->is_object()) {
            return nullptr;
        }
        const auto iter = current->find(part);
        if (iter == current->end()) {
            return nullptr;
        }
        if (dot == std::string_view::npos) {
            return &(*iter);
        }
        current = &(*iter);
        begin = dot + 1;
    }
    return nullptr;
}

void setNestedProperty(
    render::RenderGraphProperties& properties,
    std::string_view key,
    render::RenderGraphProperties value)
{
    if (!properties.is_object()) {
        properties = render::RenderGraphProperties::object();
    }

    render::RenderGraphProperties* current = &properties;
    size_t begin = 0;
    while (begin < key.size()) {
        const size_t dot = key.find('.', begin);
        const std::string part(key.substr(begin, dot == std::string_view::npos ? key.size() - begin : dot - begin));
        if (part.empty()) {
            return;
        }
        if (dot == std::string_view::npos) {
            (*current)[part] = std::move(value);
            return;
        }
        render::RenderGraphProperties& child = (*current)[part];
        if (!child.is_object()) {
            child = render::RenderGraphProperties::object();
        }
        current = &child;
        begin = dot + 1;
    }
}

void mergeRuntimeProperties(
    render::RenderGraphProperties& destination,
    const render::RenderGraphProperties& source)
{
    if (!source.is_object()) {
        return;
    }
    if (!destination.is_object()) {
        destination = render::RenderGraphProperties::object();
    }
    for (auto iter = source.begin(); iter != source.end(); ++iter) {
        if (iter.value().is_object() && destination.contains(iter.key()) && destination[iter.key()].is_object()) {
            mergeRuntimeProperties(destination[iter.key()], iter.value());
            continue;
        }
        destination[iter.key()] = iter.value();
    }
}

render::RenderGraphProperties effectiveNodeProperties(const render::RenderGraphNode& node)
{
    render::RenderGraphProperties properties = node.properties.is_object()
        ? node.properties
        : render::RenderGraphProperties::object();
    mergeRuntimeProperties(properties, node.runtimeProperties);
    return properties;
}

render::RenderGraphProperties runtimeSettingValue(
    const render::RenderGraphNode& node,
    const render::RenderGraphRuntimeSetting& setting)
{
    if (const render::RenderGraphProperties* value = nestedProperty(node.runtimeProperties, setting.key)) {
        return *value;
    }
    if (const render::RenderGraphProperties* value = nestedProperty(node.properties, setting.key)) {
        return *value;
    }
    return setting.defaultValue;
}

float floatValueOr(const render::RenderGraphProperties& value, float fallback)
{
    if (!value.is_number()) {
        return fallback;
    }
    const float result = value.get<float>();
    return std::isfinite(result) ? result : fallback;
}

int intValueOr(const render::RenderGraphProperties& value, int fallback)
{
    if (!value.is_number_integer() && !value.is_number_unsigned()) {
        return fallback;
    }
    return value.get<int>();
}

bool boolValueOr(const render::RenderGraphProperties& value, bool fallback)
{
    return value.is_boolean() ? value.get<bool>() : fallback;
}

std::string stringValueOr(const render::RenderGraphProperties& value, std::string fallback)
{
    return value.is_string() ? value.get<std::string>() : std::move(fallback);
}

void floatArrayValueOr(
    const render::RenderGraphProperties& value,
    float* outValues,
    size_t count,
    const render::RenderGraphProperties& fallback)
{
    for (size_t index = 0; index < count; ++index) {
        outValues[index] = 0.0f;
        if (fallback.is_array() && fallback.size() > index && fallback[index].is_number()) {
            outValues[index] = fallback[index].get<float>();
        }
        if (value.is_array() && value.size() > index && value[index].is_number()) {
            outValues[index] = value[index].get<float>();
        }
    }
}

bool drawRuntimeSettingControl(
    const render::RenderGraphRuntimeSetting& setting,
    const render::RenderGraphProperties& currentValue,
    render::RenderGraphProperties& outValue)
{
    const char* label = setting.label.empty() ? setting.key.c_str() : setting.label.c_str();
    if (setting.type != render::RenderGraphRuntimeSettingType::Bool &&
        setting.type != render::RenderGraphRuntimeSettingType::ActionCounter) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(label);
        ImGui::PopTextWrapPos();
        ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
    }
    switch (setting.type) {
    case render::RenderGraphRuntimeSettingType::Bool: {
        bool value = boolValueOr(currentValue, boolValueOr(setting.defaultValue, false));
        bool changed = ImGui::Checkbox("##value", &value);
        ImGui::SameLine();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(label);
        ImGui::PopTextWrapPos();
        if (ImGui::IsItemClicked()) {
            value = !value;
            changed = true;
        }
        if (changed) {
            outValue = value;
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Int: {
        int value = intValueOr(currentValue, intValueOr(setting.defaultValue, 0));
        const int minValue = intValueOr(setting.minValue, 0);
        const int maxValue = std::max(intValueOr(setting.maxValue, 100), minValue);
        if (ImGui::SliderInt("##value", &value, minValue, maxValue)) {
            outValue = std::clamp(value, minValue, maxValue);
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Float: {
        float value = floatValueOr(currentValue, floatValueOr(setting.defaultValue, 0.0f));
        const float minValue = floatValueOr(setting.minValue, 0.0f);
        const float maxValue = std::max(floatValueOr(setting.maxValue, 1.0f), minValue);
        if (ImGui::SliderFloat("##value", &value, minValue, maxValue, "%.3f")) {
            outValue = std::clamp(value, minValue, maxValue);
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Float3: {
        float values[3] = {};
        floatArrayValueOr(currentValue, values, 3, setting.defaultValue);
        if (ImGui::InputFloat3("##value", values, "%.6f")) {
            outValue = {values[0], values[1], values[2]};
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Float4: {
        float values[4] = {};
        floatArrayValueOr(currentValue, values, 4, setting.defaultValue);
        if (ImGui::InputFloat4("##value", values, "%.4f")) {
            outValue = {values[0], values[1], values[2], values[3]};
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::String: {
        const std::string value = currentValue.is_string() ? currentValue.get<std::string>() :
            (setting.defaultValue.is_string() ? setting.defaultValue.get<std::string>() : std::string{});
        std::array<char, 4096> text{};
        std::copy_n(value.data(), std::min(value.size(), text.size() - 1), text.data());
        if (ImGui::InputText("##value", text.data(), text.size(), ImGuiInputTextFlags_EnterReturnsTrue)) {
            outValue = std::string(text.data());
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Color4: {
        float values[4] = {};
        floatArrayValueOr(currentValue, values, 4, setting.defaultValue);
        if (ImGui::ColorEdit4("##value", values)) {
            outValue = {values[0], values[1], values[2], values[3]};
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Enum: {
        if (setting.options.empty()) {
            return false;
        }
        int selectedIndex = 0;
        for (int index = 0; index < static_cast<int>(setting.options.size()); ++index) {
            if (setting.options[static_cast<size_t>(index)].value == currentValue) {
                selectedIndex = index;
                break;
            }
        }
        const char* preview = setting.options[static_cast<size_t>(selectedIndex)].label.c_str();
        bool changed = false;
        if (ImGui::BeginCombo("##value", preview)) {
            for (int index = 0; index < static_cast<int>(setting.options.size()); ++index) {
                const bool selected = index == selectedIndex;
                if (ImGui::Selectable(setting.options[static_cast<size_t>(index)].label.c_str(), selected)) {
                    selectedIndex = index;
                    changed = true;
                }
                if (selected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
        if (changed) {
            outValue = setting.options[static_cast<size_t>(selectedIndex)].value;
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::ActionCounter: {
        const bool wrapLabel = ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2.0f >
            ImGui::GetContentRegionAvail().x;
        if (wrapLabel) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(label);
            ImGui::PopTextWrapPos();
        }
        if (ImGui::Button(wrapLabel ? "Apply##value" : label)) {
            const int value = std::max(intValueOr(currentValue, intValueOr(setting.defaultValue, 0)), 0);
            outValue = value + 1;
            return true;
        }
        return false;
    }
    }

    return false;
}

} // namespace editor_app_detail

void EditorApplication::drawRuntimeSettingsPanel()
{
    if (!runtimeSettingsOpen_) {
        return;
    }

    // Place the new tab alongside Scene Browser when loading an older saved layout.
    if (const ImGuiWindow* sceneWindow = ImGui::FindWindowByName("Scene Browser");
        sceneWindow != nullptr && sceneWindow->DockId != 0) {
        ImGui::SetNextWindowDockID(sceneWindow->DockId, ImGuiCond_FirstUseEver);
    }
    if (!ImGui::Begin("Runtime Settings", &runtimeSettingsOpen_)) {
        ImGui::End();
        return;
    }

    ImGui::PushID("RenderPassRuntimeSettings");
    ImGui::PushID(renderGraph_.name().c_str());
    bool hasSettings = false;
    for (const auto& graphNode : renderGraph_.nodes()) {
        auto pass = render::createRenderGraphPass(graphNode.type);
        if (pass == nullptr) { continue; }
        pass->setProperties(effectiveNodeProperties(graphNode));
        if (!hasVisibleRuntimeSettings(pass->runtimeSettings(), true)) { continue; }
        hasSettings = true;
        ImGui::PushID(static_cast<int>(graphNode.id));
        if (ImGui::CollapsingHeader(graphNode.name.c_str())) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("%s", graphNode.type.c_str());
            ImGui::PopTextWrapPos();
            if (auto* node = renderGraph_.findNode(graphNode.id)) {
                drawRuntimeSettingsForNode(*node, true, false);
            }
            ImGui::Spacing();
        }
        ImGui::PopID();
    }
    if (!hasSettings) {
        ImGui::TextDisabled("No runtime settings in this graph.");
    }
    ImGui::PopID();
    ImGui::PopID();
    ImGui::End();
}

void EditorApplication::drawCharacterRigPanel()
{
    auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
    // Keep live viewport animating continuously while breathing, SMP physics, or 360 turntable is active,
    // even if the Character Rig panel is closed or docked in a background tab.
    if (rig != nullptr && rig->wantsContinuousAnimation(&scene_)) {
        viewportPreviewNeedsRender_ = true;
    }
    tickCharacterTurntable();
    syncAutoFocusDoFIfCameraMoved();

    if (!characterRigOpen_) {
        return;
    }

    // Dock alongside Runtime Settings / Scene Browser by default.
    if (const ImGuiWindow* dockRef = ImGui::FindWindowByName("Runtime Settings");
        dockRef != nullptr && dockRef->DockId != 0) {
        ImGui::SetNextWindowDockID(dockRef->DockId, ImGuiCond_FirstUseEver);
    } else if (const ImGuiWindow* sceneWindow = ImGui::FindWindowByName("Scene Browser");
               sceneWindow != nullptr && sceneWindow->DockId != 0) {
        ImGui::SetNextWindowDockID(sceneWindow->DockId, ImGuiCond_FirstUseEver);
    }

    if (!ImGui::Begin("Character Rig", &characterRigOpen_)) {
        ImGui::End();
        return;
    }

    // =========================================================================
    // M3.5 One-Click LookDev Presets (Save / Load JSON)
    // =========================================================================
    if (ImGui::CollapsingHeader("LookDev Presets (Save / Load JSON)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ensureDiscoveredLookDevPresets();
        const bool isLoadingScene = pendingSceneLoad_.valid() || pendingSceneResourcePreparation_;
        if (!smokeTest_) { drawCharacterAssetWatch(); }

        ImGui::InputTextWithHint("Preset Name##LookDevPreset", "e.g. Dremorn_Sakura_f20",
            lookDevPresetNameBuffer_, sizeof(lookDevPresetNameBuffer_));
        ImGui::InputTextWithHint("Notes##LookDevPreset", "Optional notes...",
            lookDevPresetNotesBuffer_, sizeof(lookDevPresetNotesBuffer_));

        ImGui::BeginDisabled(!scene_.valid() || isLoadingScene || lookDevPresetNameBuffer_[0] == '\0');
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.74f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.56f, 0.86f, 1.0f));
        if (ImGui::Button("Save Preset##LookDevPreset")) {
            (void)saveCurrentLookDevPreset(lookDevPresetNameBuffer_, lookDevPresetNotesBuffer_);
        }
        ImGui::PopStyleColor(2);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                "Saves outfit scene, modular slots, 3D hairstyle & dye, rig pose/expression/morphs,\n"
                "studio lighting, portrait camera, and Cinematic DoF to LocalCharacters/LookDevPresets/.");
        }
        ImGui::SameLine();
        if (ImGui::Button("Refresh##LookDevPreset")) {
            lookDevPresetsDiscovered_ = false;
            ensureDiscoveredLookDevPresets();
        }

        ImGui::Separator();
        ImGui::TextDisabled("Saved Presets (%zu):", discoveredLookDevPresets_.size());
        if (discoveredLookDevPresets_.empty()) {
            ImGui::TextDisabled("No saved LookDev presets yet.");
        } else {
            std::filesystem::path presetToLoad;
            std::filesystem::path presetToDelete;
            const ImGuiTableFlags tableFlags =
                ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH;
            if (ImGui::BeginTable("LookDevPresetsListTable", 3, tableFlags)) {
                ImGui::TableSetupColumn("Preset", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                ImGui::TableSetupColumn("Load", ImGuiTableColumnFlags_WidthFixed, 48.0f);
                ImGui::TableSetupColumn("Delete", ImGuiTableColumnFlags_WidthFixed, 54.0f);
                for (size_t i = 0; i < discoveredLookDevPresets_.size(); ++i) {
                    const auto& item = discoveredLookDevPresets_[i];
                    ImGui::TableNextRow();
                    ImGui::PushID(static_cast<int>(i));

                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted(item.name.c_str());
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip(
                            "File: %s\nSaved: %s\nOutfit: %s%s%s",
                            item.filePath.filename().string().c_str(),
                            item.savedTimestamp.empty() ? "(unknown)" : item.savedTimestamp.c_str(),
                            item.outfitScenePath.empty() ? "(current scene)" : item.outfitScenePath.c_str(),
                            item.notes.empty() ? "" : "\nNotes: ",
                            item.notes.c_str());
                    }

                    ImGui::TableSetColumnIndex(1);
                    ImGui::BeginDisabled(isLoadingScene);
                    if (ImGui::SmallButton("Load##Preset")) {
                        presetToLoad = item.filePath;
                    }
                    ImGui::EndDisabled();

                    ImGui::TableSetColumnIndex(2);
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.55f, 0.20f, 0.20f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.72f, 0.26f, 0.26f, 1.0f));
                    if (ImGui::SmallButton("Delete##Preset")) {
                        presetToDelete = item.filePath;
                    }
                    ImGui::PopStyleColor(2);

                    ImGui::PopID();
                }
                ImGui::EndTable();
            }
            if (!presetToLoad.empty()) {
                (void)loadLookDevPresetFromFile(presetToLoad);
            } else if (!presetToDelete.empty()) {
                (void)deleteLookDevPresetFile(presetToDelete);
            }
        }
        if (!lookDevPresetStatus_.empty()) {
            ImGui::TextWrapped("%s", lookDevPresetStatus_.c_str());
        }
    }

    // =========================================================================
    // M3.2 Modular Wardrobe Switcher & Per-Slot Outfit Visibility Controls
    // =========================================================================
    if (ImGui::CollapsingHeader("Wardrobe & Modular Outfit", ImGuiTreeNodeFlags_DefaultOpen)) {
        ensureDiscoveredCharacterPresets();

        auto formatPresetLabel = [](const render::RenderSampleDesc& desc) -> std::string {
            std::string key = desc.id;
            constexpr std::string_view kPrefix = "high-quality-character-";
            if (key.starts_with(kPrefix)) {
                key.erase(0, kPrefix.size());
            }
            if (key == "anniefullbody-cocowitchiness") { return "COCOWitchiness"; }
            if (key == "anniefullbody-dremornwitchpbr") { return "DremornWitchPBR"; }
            if (key == "anniefullbody-fawniapbr") { return "FawniaPBR"; }
            if (key == "anniefullbody-sherwoodhuntress") { return "SherwoodHuntress"; }
            if (key == "annie-fullbody") { return "FullBody (WolfCut)"; }
            if (key == "annie-fullbody-base") { return "FullBody (Base)"; }
            if (key == "annie-wolfcut") { return "Portrait (WolfCut)"; }
            if (key == "annie-coven") { return "Portrait (Coven)"; }
            if (key == "annie-bae") { return "Portrait (Bae)"; }
            if (key == "annie-portrait") { return "Portrait (Base)"; }
            if (key.starts_with("anniefullbody-")) {
                key.erase(0, std::string_view("anniefullbody-").size());
            }
            return key;
        };

        auto sameScenePath = [](const std::filesystem::path& a, const std::string& relB) -> bool {
            if (a.empty() || relB.empty()) { return false; }
            std::error_code ec;
            std::filesystem::path b(relB);
            if (b.is_relative()) { b = std::filesystem::path(PROJECT_SOURCE_DIR) / b; }
            return a.filename() == b.filename();
        };

        if (!discoveredCharacterPresets_.empty()) {
            ImGui::TextDisabled("Outfit / Character Presets:");
            ImGui::SameLine();
            if (ImGui::SmallButton("Refresh##Wardrobe")) {
                characterPresetsDiscovered_ = false;
                ensureDiscoveredCharacterPresets();
            }

            const std::filesystem::path currentSceneDoc = scene_.documentPath().empty()
                ? scene_.sourcePath()
                : scene_.documentPath();
            const bool isLoadingScene = pendingSceneLoad_.valid() || pendingSceneResourcePreparation_;

            ImGui::BeginDisabled(isLoadingScene);
            const float availX = ImGui::GetContentRegionAvail().x;
            float lineX = 0.0f;
            for (size_t i = 0; i < discoveredCharacterPresets_.size(); ++i) {
                const auto& desc = discoveredCharacterPresets_[i];
                const std::string label = formatPresetLabel(desc);
                const bool active = sameScenePath(currentSceneDoc, desc.scenePath);
                const float btnW = ImGui::CalcTextSize(label.c_str()).x + ImGui::GetStyle().FramePadding.x * 2.0f;
                if (i > 0u && lineX + btnW + ImGui::GetStyle().ItemSpacing.x <= availX) {
                    ImGui::SameLine();
                } else {
                    lineX = 0.0f;
                }
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.72f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.54f, 0.82f, 1.0f));
                }
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Button(label.c_str()) && !active) {
                    switchCharacterOutfitScene(desc.scenePath);
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("%s\n%s", desc.name.c_str(), desc.scenePath.c_str());
                }
                ImGui::PopID();
                if (active) {
                    ImGui::PopStyleColor(2);
                }
                lineX += btnW + ImGui::GetStyle().ItemSpacing.x;
            }
            ImGui::EndDisabled();

            ImGui::Checkbox("Keep Camera##Wardrobe", &wardrobeKeepCameraOnSwap_);
            ImGui::SameLine();
            ImGui::Checkbox("Keep Studio Lighting##Wardrobe", &wardrobeKeepLightingOnSwap_);

            if (isLoadingScene) {
                const scene::SceneLoadProgress prog = pendingSceneResourcePreparation_
                    ? pendingSceneResourceProgress_
                    : pendingSceneLoad_.progress();
                ImGui::ProgressBar(prog.fraction, ImVec2(-1.0f, 0.0f), scene::sceneLoadPhaseName(prog.phase));
            }
        }

        // Per-slot modular outfit source checkboxes (instant zero-reload visibility toggle!)
        std::vector<size_t> outfitSlotIndices;
        uint32_t enabledSlotCount = 0u;
        for (size_t i = 0; i < scene_.sources().size(); ++i) {
            const auto& src = scene_.sources()[i];
            if (src.id != "character" && src.id != "main") {
                outfitSlotIndices.push_back(i);
                if (src.enabled) { ++enabledSlotCount; }
            }
        }

        if (!outfitSlotIndices.empty()) {
            auto containsLower = [](const std::string& hay, std::initializer_list<const char*> needles) -> bool {
                std::string low = hay;
                std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                for (const char* n : needles) {
                    if (low.find(n) != std::string::npos) { return true; }
                }
                return false;
            };
            auto isAccessorySlot = [&](const std::string& id) {
                return containsLower(id, {"belt", "waistrim", "necklace", "shoulder", "collar", "knee", "vine", "hat", "cape", "blindfold", "thighband", "bracer", "earring", "ring", "tiara", "glasses", "cloak"});
            };
            auto isCoreLayerSlot = [&](const std::string& id) {
                // Preserve body-masked base garments & opaque long sleeves/footwear so masked skin never shows holes
                std::string low = id;
                std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                if (low == "outfit_bra" || low.ends_with("_bra")) { return true; }
                return containsLower(low, {"panty", "undersuit", "bodysuit", "stocking", "shoes", "boots", "glove"});
            };
            auto prettifySlotName = [](const std::string& id) -> std::string {
                std::string s = id;
                if (s.starts_with("outfit_")) { s.erase(0, 7u); }
                bool capNext = true;
                for (char& c : s) {
                    if (c == '_' || c == '-') {
                        c = ' ';
                        capNext = true;
                    } else if (capNext) {
                        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                        capNext = false;
                    }
                }
                return s;
            };

            ImGui::Separator();
            ImGui::TextDisabled("Modular Outfit Slots (%u / %zu active):", enabledSlotCount, outfitSlotIndices.size());

            bool anySlotChanged = false;
            if (ImGui::SmallButton("All On##Slots")) {
                for (size_t idx : outfitSlotIndices) {
                    const auto& src = scene_.sources()[idx];
                    if (!src.enabled && scene_.Scene::setSourceEnabled(src.id, true)) {
                        anySlotChanged = true;
                    }
                }
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("No Accessories##Slots")) {
                for (size_t idx : outfitSlotIndices) {
                    const auto& src = scene_.sources()[idx];
                    const bool want = !isAccessorySlot(src.id);
                    if (src.enabled != want && scene_.Scene::setSourceEnabled(src.id, want)) {
                        anySlotChanged = true;
                    }
                }
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Core Layer##Slots")) {
                for (size_t idx : outfitSlotIndices) {
                    const auto& src = scene_.sources()[idx];
                    const bool want = isCoreLayerSlot(src.id);
                    if (src.enabled != want && scene_.Scene::setSourceEnabled(src.id, want)) {
                        anySlotChanged = true;
                    }
                }
            }

            if (ImGui::BeginTable("OutfitSlotsTable", 2, ImGuiTableFlags_SizingStretchSame)) {
                for (size_t idx : outfitSlotIndices) {
                    const auto& src = scene_.sources()[idx];
                    ImGui::TableNextColumn();
                    ImGui::PushID(static_cast<int>(idx));
                    bool enabled = src.enabled;
                    const std::string pretty = prettifySlotName(src.id);
                    if (ImGui::Checkbox(pretty.c_str(), &enabled)) {
                        if (scene_.Scene::setSourceEnabled(src.id, enabled)) {
                            anySlotChanged = true;
                        }
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Slot ID: %s\nFile: %s", src.id.c_str(), src.path.filename().string().c_str());
                    }
                    ImGui::PopID();
                }
                ImGui::EndTable();
            }

            if (anySlotChanged) {
                notifyScenePropertiesChanged();
                sceneStatus_ = "Updated modular wardrobe slots.";
            }
        }
    }

    // =========================================================================
    // M3.3 3D Groom Hairstyle Hot-Swap, Eyelash/Eyebrow Layers & Live Hair Dye
    // =========================================================================
    if (scene_.valid() && ImGui::CollapsingHeader("Hairstyle & Hair Dye (3D Groom)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ensureDiscoveredHairstyles();

        auto toLowerHair = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            return s;
        };
        auto groomRoleLabel = [&](const scene::GroomInstance& inst) -> const char* {
            const std::string comb = toLowerHair(inst.name + " " + inst.assetPath.generic_string());
            if (comb.find("eyelash") != std::string::npos || comb.find("lash") != std::string::npos) {
                return "3D Eyelashes";
            }
            if (comb.find("eyebrow") != std::string::npos || comb.find("brow") != std::string::npos) {
                return "3D Eyebrows";
            }
            return "Scalp Hair";
        };

        std::string activeScalpFilename;
        for (const auto& inst : scene_.groomInstances()) {
            if (std::strcmp(groomRoleLabel(inst), "Scalp Hair") == 0) {
                activeScalpFilename = toLowerHair(inst.assetPath.filename().string());
                break;
            }
        }

        if (!discoveredHairstyles_.empty()) {
            ImGui::TextDisabled("3D Groom Hairstyles (%s):", discoveredHairstylesMetric_ ? "Metric FullBody" : "Portrait");
            ImGui::SameLine();
            if (ImGui::SmallButton("Refresh##Hairstyles")) {
                hairstylesDiscovered_ = false;
                ensureDiscoveredHairstyles();
            }

            const float availX = ImGui::GetContentRegionAvail().x;
            float lineX = 0.0f;
            for (size_t i = 0; i < discoveredHairstyles_.size(); ++i) {
                const auto& hs = discoveredHairstyles_[i];
                const bool active = !activeScalpFilename.empty() &&
                    toLowerHair(hs.assetPath.filename().string()) == activeScalpFilename;
                const float btnW = ImGui::CalcTextSize(hs.name.c_str()).x + ImGui::GetStyle().FramePadding.x * 2.0f;
                if (i > 0u && lineX + btnW + ImGui::GetStyle().ItemSpacing.x <= availX) {
                    ImGui::SameLine();
                } else {
                    lineX = 0.0f;
                }
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.48f, 0.74f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.30f, 0.56f, 0.84f, 1.0f));
                }
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Button(hs.name.c_str()) && !active) {
                    switchCharacterHairstyle(hs.assetPath, hs.name);
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Hot-swap 3D Groom hairstyle\n%s", hs.assetPath.generic_string().c_str());
                }
                ImGui::PopID();
                if (active) {
                    ImGui::PopStyleColor(2);
                }
                lineX += btnW + ImGui::GetStyle().ItemSpacing.x;
            }
            ImGui::Checkbox("Keep Hairstyle on Outfit Swap##Hairstyle", &wardrobeKeepHairstyleOnSwap_);
        }

        if (!scene_.groomInstances().empty()) {
            ImGui::Separator();
            ImGui::TextDisabled("Groom Layers:");
            bool anyGroomVisChanged = false;
            for (size_t i = 0; i < scene_.groomInstances().size(); ++i) {
                const auto& inst = scene_.groomInstances()[i];
                if (i > 0u) {
                    ImGui::SameLine();
                }
                bool vis = inst.visible;
                ImGui::PushID(static_cast<int>(inst.id));
                if (ImGui::Checkbox(groomRoleLabel(inst), &vis)) {
                    if (scene_.Scene::setGroomInstanceVisible(inst.id, vis)) {
                        anyGroomVisChanged = true;
                    }
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Instance #%u: %s\n%s",
                        inst.id, inst.name.c_str(), inst.assetPath.filename().string().c_str());
                }
                ImGui::PopID();
            }
            if (anyGroomVisChanged) {
                notifyScenePropertiesChanged();
                sceneStatus_ = "Updated 3D Groom layer visibility.";
            }
        }

        if (auto* groomSub = subsystemHost_.get<render::GroomSubsystem>();
            groomSub != nullptr && !scene_.groomInstances().empty()) {
            if (initialHairAppearanceOverride_.has_value()) {
                groomSub->setHairAppearanceOverride(*initialHairAppearanceOverride_);
                initialHairAppearanceOverride_.reset();
                viewportPreviewNeedsRender_ = true;
            }
            render::GroomHairAppearanceOverride ov = groomSub->hairAppearanceOverride();
            bool hairMatChanged = false;

            ImGui::Separator();
            ImGui::TextDisabled("Real-Time Hair Color / Dye Presets (Zero-Reload GPU):");
            static constexpr render::GroomHairDyePreset kDyePresets[] = {
                render::GroomHairDyePreset::AssetDefault,
                render::GroomHairDyePreset::JetObsidian,
                render::GroomHairDyePreset::EspressoBrown,
                render::GroomHairDyePreset::ChestnutCopper,
                render::GroomHairDyePreset::HoneyBlonde,
                render::GroomHairDyePreset::PlatinumSilver,
                render::GroomHairDyePreset::SakuraRose,
                render::GroomHairDyePreset::CrimsonWine,
                render::GroomHairDyePreset::MidnightBlue,
            };

            if (ImGui::BeginTable("HairDyePresetsTable", 3, ImGuiTableFlags_SizingStretchSame)) {
                for (const render::GroomHairDyePreset preset : kDyePresets) {
                    ImGui::TableNextColumn();
                    const bool active = (!ov.enabled && preset == render::GroomHairDyePreset::AssetDefault) ||
                        (ov.enabled && preset != render::GroomHairDyePreset::AssetDefault && ov.preset == preset);
                    if (active) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.48f, 0.74f, 1.0f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.30f, 0.56f, 0.84f, 1.0f));
                    }
                    if (ImGui::Button(render::groomHairDyePresetLabel(preset), ImVec2(-1.0f, 0.0f))) {
                        const bool keepBrows = ov.harmonizeEyebrows;
                        ov = render::makeGroomHairDyeOverride(preset);
                        ov.harmonizeEyebrows = keepBrows;
                        hairMatChanged = true;
                    }
                    if (active) {
                        ImGui::PopStyleColor(2);
                    }
                }
                ImGui::EndTable();
            }

            if (ImGui::TreeNodeEx("Fine-Tune Melanin, Dye & Gloss##HairDye", ImGuiTreeNodeFlags_DefaultOpen)) {
                auto enableCustomEdit = [&]() {
                    ov.enabled = true;
                    hairMatChanged = true;
                };
                if (ImGui::SliderFloat("Melanin##Hair", &ov.melanin, 0.02f, 0.98f, "%.2f")) {
                    enableCustomEdit();
                }
                if (ImGui::SliderFloat("Melanin Redness##Hair", &ov.melaninRedness, 0.0f, 1.0f, "%.2f")) {
                    enableCustomEdit();
                }
                if (ImGui::SliderFloat("Dye Absorption Blend##Hair", &ov.dyeWeight, 0.0f, 1.0f, "%.2f")) {
                    enableCustomEdit();
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("0.0 = pure Chiang physical melanin; 1.0 = full Chiang color-dye absorption.");
                }
                auto linearToSrgb = [](float c) -> float {
                    c = std::clamp(c, 0.0f, 1.0f);
                    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
                };
                auto srgbToLinear = [](float c) -> float {
                    c = std::clamp(c, 0.0f, 1.0f);
                    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
                };
                float srgbTint[3] = {
                    linearToSrgb(ov.dyeTint.x),
                    linearToSrgb(ov.dyeTint.y),
                    linearToSrgb(ov.dyeTint.z),
                };
                if (ImGui::ColorEdit3("Dye Tint##Hair", srgbTint)) {
                    ov.dyeTint = float3(
                        srgbToLinear(srgbTint[0]),
                        srgbToLinear(srgbTint[1]),
                        srgbToLinear(srgbTint[2]));
                    if (ov.dyeWeight < 0.05f) {
                        ov.dyeWeight = 1.0f;
                    }
                    enableCustomEdit();
                }
                if (ImGui::SliderFloat("Gloss Roughness (Long.)##Hair", &ov.longitudinalRoughness, 0.10f, 0.55f, "%.2f")) {
                    enableCustomEdit();
                }
                if (ImGui::SliderFloat("Highlight Spread (Azim.)##Hair", &ov.azimuthalRoughness, 0.12f, 0.60f, "%.2f")) {
                    enableCustomEdit();
                }
                if (ImGui::SliderFloat("Cuticle Angle##Hair", &ov.cuticleAngleDegrees, 1.0f, 6.0f, "%.1f deg")) {
                    enableCustomEdit();
                }
                if (ImGui::Checkbox("Harmonize Eyebrows (Keep Lashes Dark)##Hair", &ov.harmonizeEyebrows)) {
                    if (ov.enabled) {
                        hairMatChanged = true;
                    }
                }
                if (ov.enabled) {
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Reset##HairDye")) {
                        ov = render::makeGroomHairDyeOverride(render::GroomHairDyePreset::AssetDefault);
                        hairMatChanged = true;
                    }
                }
                ImGui::TreePop();
            }

            if (hairMatChanged) {
                groomSub->setHairAppearanceOverride(ov);
                viewportPreviewNeedsRender_ = true;
            }
        }
    }

    // =========================================================================
    // M3.2 Portrait Studio Lighting Presets & Live Light Rig Controls
    // =========================================================================
    if (scene_.valid() && ImGui::CollapsingHeader("Portrait Studio Lighting", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool studioChanged = false;
        static constexpr std::pair<render::StudioLightingPreset, const char*> kStudioPresets[] = {
            {render::StudioLightingPreset::SceneDefault,    "Scene Default"},
            {render::StudioLightingPreset::DualRimWarmCool, "Dual Rim"},
            {render::StudioLightingPreset::SoftboxBeauty,   "Softbox"},
            {render::StudioLightingPreset::DramaticSideRim, "Dramatic Rim"},
            {render::StudioLightingPreset::GoldenHour,      "Golden Hour"},
            {render::StudioLightingPreset::NeonCyberDuo,    "Neon Cyber"},
        };

        if (ImGui::BeginTable("StudioLightingPresetsTable", 3, ImGuiTableFlags_SizingStretchSame)) {
            for (const auto& [preset, label] : kStudioPresets) {
                ImGui::TableNextColumn();
                const bool active = (studioLightingControls_.preset == preset);
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.48f, 0.74f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.30f, 0.56f, 0.84f, 1.0f));
                }
                if (ImGui::Button(label, ImVec2(-1.0f, 0.0f))) {
                    studioLightingControls_.preset = preset;
                    studioLightingControls_.rigAzimuthOffsetDeg = 0.0f;
                    studioLightingControls_.keyIntensityScale = 1.0f;
                    studioLightingControls_.rimIntensityScale = 1.0f;
                    studioLightingControls_.envIntensityScale = 1.0f;
                    studioLightingControls_.envRotationOffsetDeg = 0.0f;
                    studioLightingControls_.exposureOffsetEV = 0.0f;
                    studioChanged = true;
                }
                if (active) {
                    ImGui::PopStyleColor(2);
                }
            }
            ImGui::EndTable();
        }

        studioChanged |= ImGui::SliderFloat("Rig Azimuth", &studioLightingControls_.rigAzimuthOffsetDeg, -180.0f, 180.0f, "%+.0f deg");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Rotate all portrait studio key & rim lights around the character in real time.");
        }
        studioChanged |= ImGui::SliderFloat("Key Intensity", &studioLightingControls_.keyIntensityScale, 0.0f, 2.5f, "%.2fx");
        studioChanged |= ImGui::SliderFloat("Rim / Fill Intensity", &studioLightingControls_.rimIntensityScale, 0.0f, 2.5f, "%.2fx");
        studioChanged |= ImGui::SliderFloat("Studio HDRI Intensity", &studioLightingControls_.envIntensityScale, 0.0f, 2.5f, "%.2fx");
        studioChanged |= ImGui::SliderFloat("HDRI Rotation", &studioLightingControls_.envRotationOffsetDeg, -180.0f, 180.0f, "%+.0f deg");
        studioChanged |= ImGui::SliderFloat("Exposure Offset", &studioLightingControls_.exposureOffsetEV, -2.0f, 2.0f, "%+.2f EV");
        if (ImGui::SmallButton("Reset Modifiers##StudioLight")) {
            studioLightingControls_.rigAzimuthOffsetDeg = 0.0f;
            studioLightingControls_.keyIntensityScale = 1.0f;
            studioLightingControls_.rimIntensityScale = 1.0f;
            studioLightingControls_.envIntensityScale = 1.0f;
            studioLightingControls_.envRotationOffsetDeg = 0.0f;
            studioLightingControls_.exposureOffsetEV = 0.0f;
            studioChanged = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("Active: %s", render::studioLightingPresetName(studioLightingControls_.preset));

        if (studioChanged) {
            applyStudioLightingControls();
        }
    }

    // =========================================================================
    // M3.4 Portrait Camera Presets, Focal Length, 360 Turntable & Clean HD Snapshot
    // =========================================================================
    if (scene_.valid() && ImGui::CollapsingHeader("Camera Presets, Turntable & Snapshot", ImGuiTreeNodeFlags_DefaultOpen)) {
        static constexpr render::CharacterCameraPreset kCamPresets[] = {
            render::CharacterCameraPreset::FullBodyFront,
            render::CharacterCameraPreset::UpperBodyBust,
            render::CharacterCameraPreset::FaceCloseup,
            render::CharacterCameraPreset::SideProfile,
            render::CharacterCameraPreset::BackDetail,
            render::CharacterCameraPreset::LowAngleRunway,
        };

        if (ImGui::BeginTable("CharacterCameraPresetsTable", 3, ImGuiTableFlags_SizingStretchSame)) {
            for (const render::CharacterCameraPreset preset : kCamPresets) {
                ImGui::TableNextColumn();
                const bool active = (characterCameraControls_.activePreset == preset);
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.48f, 0.74f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.30f, 0.56f, 0.84f, 1.0f));
                }
                if (ImGui::Button(render::characterCameraPresetLabel(preset), ImVec2(-1.0f, 0.0f))) {
                    characterCameraControls_.activePreset = preset;
                    characterCameraControls_.focalLengthMm = render::characterCameraDefaultFocalMm(preset);
                    characterCameraControls_.orbitAzimuthOffsetDeg = 0.0f;
                    characterCameraControls_.orbitElevationOffsetDeg = 0.0f;
                    characterCameraControls_.distanceScale = 1.0f;
                    characterCameraControls_.targetHeightOffsetM = 0.0f;
                    applyCharacterCameraControls(/*cameraCut=*/true);
                }
                if (active) {
                    ImGui::PopStyleColor(2);
                }
            }
            ImGui::EndTable();
        }

        bool cameraEdited = false;
        ImGui::TextDisabled("Cinema Prime Lens (Dolly-Zoom Framing Lock):");
        static constexpr float kLensButtons[] = {35.0f, 50.0f, 85.0f, 135.0f};
        if (ImGui::BeginTable("CharacterLensPresetsTable", 4, ImGuiTableFlags_SizingStretchSame)) {
            for (const float mm : kLensButtons) {
                ImGui::TableNextColumn();
                const bool active = std::abs(characterCameraControls_.focalLengthMm - mm) < 1.5f;
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.48f, 0.74f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.30f, 0.56f, 0.84f, 1.0f));
                }
                char label[24];
                std::snprintf(label, sizeof(label), "%.0fmm##Lens", mm);
                if (ImGui::Button(label, ImVec2(-1.0f, 0.0f))) {
                    characterCameraControls_.focalLengthMm = mm;
                    cameraEdited = true;
                }
                if (active) {
                    ImGui::PopStyleColor(2);
                }
            }
            ImGui::EndTable();
        }

        const double vfov = render::focalLengthMmToVerticalFovDeg(characterCameraControls_.focalLengthMm);
        char focalFmt[48];
        std::snprintf(focalFmt, sizeof(focalFmt), "%%.0f mm (vFOV %.1f deg)", vfov);
        cameraEdited |= ImGui::SliderFloat("Focal Length##CharCam", &characterCameraControls_.focalLengthMm, 24.0f, 150.0f, focalFmt);
        cameraEdited |= ImGui::SliderFloat("Orbit Azimuth##CharCam", &characterCameraControls_.orbitAzimuthOffsetDeg, -180.0f, 180.0f, "%+.0f deg");
        cameraEdited |= ImGui::SliderFloat("Orbit Elevation##CharCam", &characterCameraControls_.orbitElevationOffsetDeg, -25.0f, 35.0f, "%+.1f deg");
        cameraEdited |= ImGui::SliderFloat("Framing Zoom##CharCam", &characterCameraControls_.distanceScale, 0.55f, 1.80f, "%.2fx");
        cameraEdited |= ImGui::SliderFloat("Target Height##CharCam", &characterCameraControls_.targetHeightOffsetM, -0.25f, 0.25f, "%+.3f m");

        if (cameraEdited) {
            applyCharacterCameraControls(/*cameraCut=*/false);
        }

        // M3.5 Cinematic Depth of Field (Physical Thin-Lens Bokeh)
        ImGui::Separator();
        ImGui::TextDisabled("Depth of Field (Cinematic Bokeh):");
        const bool hasDoFNode = (renderGraph_.findNode(render::kDepthOfFieldGraphNodeName) != nullptr);
        if (!hasDoFNode) {
            ImGui::TextDisabled("Active RenderGraph does not include a DepthOfField pass.");
        } else {
            bool dofEdited = false;
            dofEdited |= ImGui::Checkbox("Enable DoF##CharDoF", &characterDoFControls_.enabled);
            ImGui::SameLine();
            const bool prevAutoFocus = characterDoFControls_.autoFocusFace;
            if (ImGui::Checkbox("Auto-Focus Face/Eyes##CharDoF", &characterDoFControls_.autoFocusFace)) {
                if (prevAutoFocus && !characterDoFControls_.autoFocusFace) {
                    characterDoFControls_.focusDistanceM = lastComputedAutoFocusDistanceM_;
                }
                dofEdited = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Automatically computes exact view-Z distance from the camera to the character's eyes/face.");
            }

            ImGui::BeginDisabled(!characterDoFControls_.enabled);
            static constexpr float kApertureStops[] = {1.4f, 2.0f, 2.8f, 4.0f, 5.6f, 8.0f};
            if (ImGui::BeginTable("CharacterDoFApertureTable", 6, ImGuiTableFlags_SizingStretchSame)) {
                for (const float fstop : kApertureStops) {
                    ImGui::TableNextColumn();
                    const bool active = std::abs(characterDoFControls_.fStop - fstop) < 0.08f;
                    if (active) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.48f, 0.74f, 1.0f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.30f, 0.56f, 0.84f, 1.0f));
                    }
                    char label[24];
                    std::snprintf(label, sizeof(label), "f/%.1f##DoF", fstop);
                    if (ImGui::Button(label, ImVec2(-1.0f, 0.0f))) {
                        characterDoFControls_.fStop = fstop;
                        dofEdited = true;
                    }
                    if (active) {
                        ImGui::PopStyleColor(2);
                    }
                }
                ImGui::EndTable();
            }

            dofEdited |= ImGui::SliderFloat("Aperture (f-stop)##CharDoF", &characterDoFControls_.fStop,
                1.4f, 16.0f, "f/%.1f", ImGuiSliderFlags_Logarithmic);

            if (characterDoFControls_.autoFocusFace) {
                ImGui::BeginDisabled(true);
                float autoFocusDisplayM = lastComputedAutoFocusDistanceM_;
                ImGui::SliderFloat("Focus Distance##CharDoF", &autoFocusDisplayM, 0.15f, 8.0f, "%.3f m (Auto)");
                ImGui::EndDisabled();
            } else {
                dofEdited |= ImGui::SliderFloat("Focus Distance##CharDoF", &characterDoFControls_.focusDistanceM,
                    0.15f, 8.0f, "%.3f m");
            }

            dofEdited |= ImGui::SliderFloat("Bokeh Highlight Boost##CharDoF", &characterDoFControls_.bokehHighlightBoost,
                0.0f, 2.0f, "%.2f");
            dofEdited |= ImGui::SliderFloat("Max Blur Radius##CharDoF", &characterDoFControls_.maxBlurRadiusPx,
                4.0f, 48.0f, "%.0f px");
            ImGui::EndDisabled();

            if (dofEdited) {
                applyCharacterDoFControls(/*forceRender=*/true);
            }
        }

        ImGui::Separator();
        ImGui::TextDisabled("360 deg Smooth Turntable:");
        if (characterCameraControls_.turntableEnabled) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.58f, 0.36f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.25f, 0.68f, 0.42f, 1.0f));
        }
        if (ImGui::Button(characterCameraControls_.turntableEnabled ? "Pause Turntable##CharCam" : "Start 360 Turntable##CharCam")) {
            characterCameraControls_.turntableEnabled = !characterCameraControls_.turntableEnabled;
            turntableLastTickSeconds_ = 0.0;
            if (characterCameraControls_.turntableEnabled) {
                applyCharacterCameraControls(/*cameraCut=*/false);
            }
        }
        if (characterCameraControls_.turntableEnabled) {
            ImGui::PopStyleColor(2);
        }
        ImGui::SameLine();
        if (ImGui::Button("Reverse##Turntable")) {
            characterCameraControls_.turntableSpeedDegPerSec = -characterCameraControls_.turntableSpeedDegPerSec;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset Orbit##Turntable")) {
            characterCameraControls_.orbitAzimuthOffsetDeg = 0.0f;
            characterCameraControls_.orbitElevationOffsetDeg = 0.0f;
            characterCameraControls_.distanceScale = 1.0f;
            characterCameraControls_.targetHeightOffsetM = 0.0f;
            applyCharacterCameraControls(/*cameraCut=*/true);
        }
        ImGui::SliderFloat("Turntable Speed##CharCam", &characterCameraControls_.turntableSpeedDegPerSec, -60.0f, 60.0f, "%+.1f deg/s");
        ImGui::Checkbox("Pause on Manual Drag##Turntable", &characterCameraControls_.turntablePauseOnDrag);
        ImGui::SameLine();
        ImGui::Checkbox("Sync Studio Light Rig##Turntable", &characterCameraControls_.turntableSyncLightRig);
        // M5.4A Damped World Root Motion Follow-Camera Controls
        ImGui::Separator();
        ImGui::TextDisabled("World Root Motion Follow-Camera (M5.4A):");
        bool followCamChanged = false;
        followCamChanged |= ImGui::Checkbox("Follow Character Root##CharCamM54", &characterCameraControls_.followCharacterRoot);
        ImGui::SameLine();
        followCamChanged |= ImGui::Checkbox("Follow Heading Yaw##CharCamM54", &characterCameraControls_.followCharacterHeading);
        if (characterCameraControls_.followCharacterRoot || characterCameraControls_.followCharacterHeading) {
            followCamChanged |= ImGui::SliderFloat("Follow Damping (tau)##CharCamM54",
                &characterCameraControls_.followDampingTauSec, 0.0f, 0.80f, "%.2f s");
        }
        if (followCamChanged) {
            applyCharacterCameraControls(/*cameraCut=*/false);
        }

        ImGui::Separator();
        ImGui::TextDisabled("One-Click Clean HD Snapshot (Zero UI Overlay):");
        ImGui::InputText("Save Folder##Snapshot", snapshotDirectoryBuffer_, sizeof(snapshotDirectoryBuffer_));
        const bool canSnap = viewportPreviewValid_ && pendingCleanSnapshotPath_.empty();
        ImGui::BeginDisabled(!canSnap);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.74f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.56f, 0.86f, 1.0f));
        char snapBtnLabel[64];
        if (viewportTextureWidth_ > 0u && viewportTextureHeight_ > 0u) {
            std::snprintf(snapBtnLabel, sizeof(snapBtnLabel), "Capture Clean HD PNG (%ux%u)##Snapshot",
                viewportTextureWidth_, viewportTextureHeight_);
        } else {
            std::snprintf(snapBtnLabel, sizeof(snapBtnLabel), "Capture Clean HD PNG##Snapshot");
        }
        if (ImGui::Button(snapBtnLabel, ImVec2(-1.0f, 0.0f))) {
            pendingCleanSnapshotPath_ = buildDefaultCleanSnapshotPath();
            viewportPreviewNeedsRender_ = true;
        }
        ImGui::PopStyleColor(2);
        ImGui::EndDisabled();
        if (!lastCleanSnapshotStatus_.empty()) {
            ImGui::TextWrapped("%s", lastCleanSnapshotStatus_.c_str());
        }
    }

    if (rig == nullptr || !rig->hasActiveRigForScene(&scene_)) {
        ImGui::Separator();
        ImGui::TextDisabled("No character rig (.mcrig.json) loaded for this scene.");
        ImGui::TextWrapped("Select a full-body outfit preset above (e.g. COCOWitchiness or FawniaPBR) for posing, facial vitality, SMP cloth, and GPU morph sliders.");
        ImGui::End();
        return;
    }

    const render::CharacterRigStatus st = rig->status();
    ImGui::Text("Rig: %s", st.rigName.c_str());
    ImGui::TextDisabled("%u XPMSSE + %u SMP bones | %u meshes | %u verts | %u morphs",
        st.xpmsseBoneCount,
        st.customBoneCount,
        st.matchedMeshCount,
        st.skinnedVertexCount,
        st.morphEntryCount);
    if (st.smpChainCount > 0u || st.smpLeafBoneCount > 0u ||
        st.softBodyBreastBoneCount > 0u || st.softBodyGluteBoneCount > 0u) {
        ImGui::TextDisabled("SMP: %u chains (%u bones, %u links) | %u leaves | %u colliders",
            st.smpChainCount,
            st.smpChainBoneCount,
            st.smpLateralLinkCount,
            st.smpLeafBoneCount,
            st.smpBodyColliderCount);
        ImGui::TextDisabled("3BA SoftBody: %u breast | %u glute | %u belly bones",
            st.softBodyBreastBoneCount,
            st.softBodyGluteBoneCount,
            st.softBodyBellyBoneCount);
    }
    if (st.facialSliderCount > 0u || st.hasEyeRig) {
        ImGui::TextDisabled("Facial Vitality: %u face morphs | Eye Rig: %s",
            st.facialSliderCount,
            st.hasEyeRig ? "Active (L+R Sphere)" : "None");
    }
    if (st.hasLoadedClip) {
        ImGui::TextDisabled("HKX Clip: %s (%.2fs / %.2fs | %u bones%s)",
            st.loadedClipLabel.c_str(),
            st.loadedClipTimeSeconds,
            st.loadedClipDurationSeconds,
            st.loadedClipMatchedTrackCount,
            st.crossFadeActive ? " | Blending" : "");
    }
    if (st.animStateMachineActive) {
        if (st.animTransitionBlending) {
            ImGui::TextDisabled("Anim SM: %s -> %s (%.0f%%) | Heading %+.1f deg | %u cached",
                st.animOutgoingClipLabel.c_str(),
                st.animCurrentClipLabel.c_str(),
                st.animTransitionAlpha * 100.0f,
                st.animHeadingYawDeg,
                st.animCachedClipCount);
        } else {
            ImGui::TextDisabled("Anim SM: [%s] %s | Heading %+.1f deg | %u cached",
                st.animTimelineSegmentLabel.empty() ? render::characterAnimStateDisplayName(st.animCurrentState) : st.animTimelineSegmentLabel.c_str(),
                st.animCurrentClipLabel.c_str(),
                st.animHeadingYawDeg,
                st.animCachedClipCount);
        }
    }
    if (st.facialPerformanceActive) {
        ImGui::TextDisabled("Facial Perf (M4.5C): [%u/%u %s] Viseme=%s Speech=%.0f%% (%.2fs/%.2fs)",
            st.facialPerformanceCueIndex + 1u,
            std::max(1u, st.facialPerformanceCueCount),
            st.facialPerformanceCueLabel.c_str(),
            st.facialPerformanceActiveViseme.empty() ? "-" : st.facialPerformanceActiveViseme.c_str(),
            st.facialPerformanceSpeechEnvelope * 100.0f,
            st.facialPerformanceTimeSeconds,
            st.facialPerformanceDurationSeconds);
    }
    if (st.ozzCompiledIn) {
        const double compPct = (st.ozzTotalSourceBytes > 0u)
            ? (100.0 * static_cast<double>(st.ozzTotalCompressedBytes) / static_cast<double>(st.ozzTotalSourceBytes))
            : 0.0;
        ImGui::TextDisabled(
            "ozz-animation (M5.1/M5.2): %s (%u jnts / %u SoA | %u clips [%u add], %.1f KiB [%.0f%%] | %.1f us%s)",
            st.ozzActive ? "SIMD Active" : "Legacy Scalar",
            st.ozzJointCount,
            st.ozzSoaJointCount,
            st.ozzCachedClipCount,
            st.ozzAdditiveClipCount,
            static_cast<double>(st.ozzTotalCompressedBytes) / 1024.0,
            compPct,
            st.lastAnimEvalMicroseconds,
            (st.lastOzzEvalMicroseconds > 0.0f && st.lastLegacyEvalMicroseconds > 0.0f) ? " A/B" : "");
        if (st.ozzPartialLayerActive || st.ozzAdditiveLayerActive || st.ozzTwoBoneIkActive || st.ozzAimIkActive || st.ozzFootLockActive) {
            ImGui::TextDisabled(
                "  M5.2/5.3: Partial=%s(%uj) | Add=%s | IK2B=%s | Aim=%s | FootLock L:%.0f%%/R:%.0f%% Drop:%.1fmm",
                st.ozzPartialLayerActive ? render::characterOzzPartialMaskName(st.ozzPartialMask) : "off",
                st.ozzPartialLayerActive ? st.ozzPartialMaskedJointCount : 0u,
                st.ozzAdditiveLayerActive ? st.ozzAdditiveClipLabel.c_str() : "off",
                st.ozzTwoBoneIkActive ? "on" : "off",
                st.ozzAimIkActive ? (st.ozzAimIkReached ? "ok" : "lim") : "off",
                st.ozzLeftFootLockWeight * 100.0f,
                st.ozzRightFootLockWeight * 100.0f,
                st.ozzPelvisDropMeters * 1000.0f);
        }
    }
    if (st.hasRigLogicDna) {
        ImGui::TextDisabled("OpenRigLogic DNA: %s (%s | GUI %u, Raw %u, PSD %u, Jnt %u, BS %u, Map %u | %.2f us)",
            st.rigLogicDnaName.c_str(),
            st.rigLogicActive ? "Active" : "Bypassed",
            st.rigLogicGuiControlCount,
            st.rigLogicRawControlCount,
            st.rigLogicPsdCount,
            st.rigLogicJointCount,
            st.rigLogicBlendShapeCount,
            st.rigLogicAnimatedMapCount,
            st.rigLogicEvalMicroseconds);
    }

    render::CharacterRigRuntimeControls ctrl = rig->controls();
    bool ctrlChanged = false;
    bool triggerCrossFade = false;

    ImGui::Separator();
    if (ImGui::CollapsingHeader("Rig & Pose", ImGuiTreeNodeFlags_DefaultOpen)) {
        ctrlChanged |= ImGui::Checkbox("Enable Character Rig", &ctrl.enabled);

        static constexpr const char* kPoseLabels[] = {
            "Bind A-Pose",
            "Relaxed Studio",
            "Runway",
            "Catwalk Walk (Loop)",
            "Skyrim HKX Clip",
            "HKX State Machine (M4.5B)",
        };
        int poseIdx = static_cast<int>(ctrl.posePreset);
        ImGui::BeginDisabled(!ctrl.enabled);
        if (ImGui::Combo("Pose Preset", &poseIdx, kPoseLabels, static_cast<int>(std::size(kPoseLabels)))) {
            const auto newPreset = static_cast<render::CharacterPosePreset>(poseIdx);
            if (newPreset != ctrl.posePreset) {
                triggerCrossFade = true;
                ctrl.posePreset = newPreset;
                ctrlChanged = true;
            }
        }
        if (ctrl.posePreset == render::CharacterPosePreset::CatwalkWalk) {
            ctrlChanged |= ImGui::SliderFloat("Walk Cadence", &ctrl.walkCadenceHz, 0.35f, 1.40f, "%.2f Hz");
            ctrlChanged |= ImGui::SliderFloat("Stride Length", &ctrl.walkStrideScale, 0.40f, 1.40f, "%.2fx");
        }
        ctrlChanged |= ImGui::Checkbox("Dual-Quaternion Skinning (DQS)", &ctrl.useDualQuaternionSkinning);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Checked: artifact-free DQS on elbows/wrists/knees/ankles. Unchecked: LBS.");
        }
        ctrlChanged |= ImGui::Checkbox("Analytical 2-Bone Leg IK", &ctrl.legIkEnabled);
        ImGui::EndDisabled();
    }

    // =========================================================================
    // M4.5B Multi-HKX Skeletal Animation State Machine & Timeline Choreography
    // =========================================================================
    ImGui::BeginDisabled(!ctrl.enabled);
    if (ImGui::CollapsingHeader("Animation State Machine & Timeline (M4.5B)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ensureDiscoveredAnimationClips();

        static constexpr const char* kTimelineLabels[] = {
            "Manual States",
            "Runway Showcase (Idle-Walk-Turn-Pose-Wave)",
            "Locomotion Cycle (Idle-Walk-Run-Turn)",
            "Editorial Poses (SVFI + Wave)",
        };
        int tlIdx = static_cast<int>(ctrl.animTimelinePreset);
        if (ImGui::Combo("Choreography##AnimSM", &tlIdx, kTimelineLabels, static_cast<int>(std::size(kTimelineLabels)))) {
            const auto newPreset = static_cast<render::CharacterAnimTimelinePreset>(tlIdx);
            rig->setAnimTimelinePreset(newPreset, /*switchToStateMachine=*/true, /*resetTime=*/true);
            ctrl = rig->controls();
            if (newPreset == render::CharacterAnimTimelinePreset::Off) {
                (void)rig->requestAnimState(ctrl.animTargetState, -1.0f, true);
                ctrl = rig->controls();
            }
            animationClipStatus_ = std::string("Timeline: ") + render::characterAnimTimelineDisplayName(newPreset);
            viewportPreviewNeedsRender_ = true;
        }

        // Interactive live state trigger buttons (4x2 layout)
        ImGui::TextDisabled("Live State Triggers (C2 Quintic Dual-Clip Blend):");
        const float smAvail = ImGui::GetContentRegionAvail().x;
        const float smBtnW = std::max(64.0f, (smAvail - ImGui::GetStyle().ItemSpacing.x * 3.0f) * 0.25f);
        for (size_t si = 0u; si < render::kCharacterAnimStateCount; ++si) {
            const auto sId = static_cast<render::CharacterAnimStateId>(si);
            if (si % 4u != 0u) {
                ImGui::SameLine();
            }
            const bool isActiveState = (ctrl.posePreset == render::CharacterPosePreset::AnimationStateMachine) &&
                (st.animCurrentState == sId);
            const bool isBlendingOut = (ctrl.posePreset == render::CharacterPosePreset::AnimationStateMachine) &&
                st.animTransitionBlending && (st.animOutgoingState == sId);
            if (isActiveState) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.56f, 0.42f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.68f, 0.50f, 1.0f));
            } else if (isBlendingOut) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.54f, 0.42f, 0.16f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.66f, 0.52f, 0.22f, 1.0f));
            }
            ImGui::PushID(static_cast<int>(si) + 4500);
            if (ImGui::Button(render::characterAnimStateDisplayName(sId), ImVec2(smBtnW, 0.0f))) {
                std::string smErr;
                auto res = rig->requestAnimState(sId, -1.0f, /*switchToStateMachine=*/true, &smErr);
                if (res) {
                    ctrl = rig->controls();
                    animationClipStatus_ = std::string("State -> ") + render::characterAnimStateDisplayName(sId);
                    viewportPreviewNeedsRender_ = true;
                } else {
                    animationClipStatus_ = "State switch failed: " + smErr;
                }
            }
            if (ImGui::IsItemHovered()) {
                const std::string boundName = rig->animStateClipBinding(sId);
                ImGui::SetTooltip("Bound clip: %s\nClick for smooth C2 quintic dual-clip transition",
                    boundName.empty() ? "(auto)" : boundName.c_str());
            }
            ImGui::PopID();
            if (isActiveState || isBlendingOut) {
                ImGui::PopStyleColor(2);
            }
        }

        // Live blend telemetry bar & transport controls
        if (ctrl.posePreset == render::CharacterPosePreset::AnimationStateMachine) {
            if (st.animTransitionBlending) {
                char blendBuf[128];
                std::snprintf(blendBuf, sizeof(blendBuf), "Blending: %s -> %s (%.0f%%)",
                    st.animOutgoingClipLabel.c_str(), st.animCurrentClipLabel.c_str(), st.animTransitionAlpha * 100.0f);
                ImGui::ProgressBar(st.animTransitionAlpha, ImVec2(-1.0f, 0.0f), blendBuf);
            }

            if (ctrl.clipPlaying) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.56f, 0.36f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.25f, 0.66f, 0.42f, 1.0f));
            }
            if (ImGui::Button(ctrl.clipPlaying ? "Pause##AnimSM" : "Play##AnimSM")) {
                ctrl.clipPlaying = !ctrl.clipPlaying;
                ctrlChanged = true;
            }
            if (ctrl.clipPlaying) {
                ImGui::PopStyleColor(2);
            }
            ImGui::SameLine();
            if (ImGui::Button("Restart##AnimSM")) {
                if (ctrl.animTimelinePreset != render::CharacterAnimTimelinePreset::Off) {
                    rig->setAnimTimelinePreset(ctrl.animTimelinePreset, true, true);
                    ctrl = rig->controls();
                } else {
                    (void)rig->requestAnimState(ctrl.animTargetState, 0.0f, true);
                    ctrl = rig->controls();
                }
                viewportPreviewNeedsRender_ = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset Heading##AnimSM")) {
                rig->resetAnimStateMachineHeading();
                viewportPreviewNeedsRender_ = true;
            }
            ImGui::SameLine();
            ImGui::TextDisabled("Yaw: %+.1f deg", st.animHeadingYawDeg);

            if (ctrl.animTimelinePreset != render::CharacterAnimTimelinePreset::Off) {
                float tlTime = rig->animTimelineTimeSeconds();
                const float tlDur = std::max(rig->animTimelineDurationSeconds(), 0.1f);
                char tlFmt[96];
                std::snprintf(tlFmt, sizeof(tlFmt), "%.2fs / %.2fs [%u/%u %s]",
                    tlTime, tlDur, st.animTimelineSegmentIndex + 1u, std::max(1u, st.animTimelineSegmentCount),
                    st.animTimelineSegmentLabel.c_str());
                if (ImGui::SliderFloat("Timeline##AnimSM", &tlTime, 0.0f, tlDur, tlFmt)) {
                    rig->setAnimTimelineTimeSeconds(tlTime);
                    viewportPreviewNeedsRender_ = true;
                }
                // Clickable cue jump chips
                const auto& segs = rig->animTimelineSegments();
                float cueStart = 0.0f;
                float chipX = 0.0f;
                for (size_t ci = 0u; ci < segs.size(); ++ci) {
                    const float chipW = ImGui::CalcTextSize(segs[ci].label.c_str()).x + ImGui::GetStyle().FramePadding.x * 2.0f;
                    if (ci > 0u && chipX + chipW + ImGui::GetStyle().ItemSpacing.x <= smAvail) {
                        ImGui::SameLine();
                    } else {
                        chipX = 0.0f;
                    }
                    const bool curSeg = (ci == st.animTimelineSegmentIndex);
                    if (curSeg) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.50f, 0.78f, 1.0f));
                    }
                    ImGui::PushID(static_cast<int>(ci) + 4600);
                    if (ImGui::SmallButton(segs[ci].label.c_str())) {
                        rig->setAnimTimelineTimeSeconds(cueStart + std::min(segs[ci].blendInSec * 0.5f, 0.15f));
                        viewportPreviewNeedsRender_ = true;
                    }
                    ImGui::PopID();
                    if (curSeg) {
                        ImGui::PopStyleColor(1);
                    }
                    chipX += chipW + ImGui::GetStyle().ItemSpacing.x;
                    cueStart += std::max(segs[ci].durationSec, 0.05f);
                }
                ctrlChanged |= ImGui::Checkbox("Loop Timeline##AnimSM", &ctrl.animTimelineLoop);
                ImGui::SameLine();
                ctrlChanged |= ImGui::Checkbox("Sync Facial Expressions##AnimSM", &ctrl.animTimelineSyncExpressions);
            }
        }

        ctrlChanged |= ImGui::SliderFloat("Transition Blend Scale##AnimSM", &ctrl.animStateBlendScale, 0.25f, 2.50f, "%.2fx");
        ctrlChanged |= ImGui::Checkbox("Turn Root Heading Yaw##AnimSM", &ctrl.animApplyTurnRootYaw);
        ImGui::SameLine();
        ctrlChanged |= ImGui::Checkbox("Floor Contact IK##AnimSM", &ctrl.clipFloorContactIk);
        if (st.ozzCompiledIn) {
            ctrlChanged |= ImGui::Checkbox("ozz-animation SIMD Backend (M5.1)##AnimSM", &ctrl.ozzAnimationEnabled);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Checked: 4-wide SIMD SamplingJob + BlendingJob + LocalToModelJob with auto-compressed .ozz cache.\n"
                    "Unchecked: Legacy scalar .mcanim.bin evaluator for 1:1 A/B verification.");
            }
            if (st.lastOzzEvalMicroseconds > 0.0f || st.lastLegacyEvalMicroseconds > 0.0f) {
                ImGui::SameLine();
                ImGui::TextDisabled("ozz %.1fus / legacy %.1fus",
                    st.lastOzzEvalMicroseconds, st.lastLegacyEvalMicroseconds);
            }

            if (ctrl.ozzAnimationEnabled &&
                ImGui::TreeNodeEx("ozz Layered Blending & IK (M5.2)##AnimSM", ImGuiTreeNodeFlags_DefaultOpen)) {
                static constexpr const char* kMaskLabels[] = {
                    "Off (Full Body Base)",
                    "Upper Body (Torso + Both Arms + Head)",
                    "Upper Body (Keep Gaze)",
                    "Right Arm Wave (Keep Left Arm Swing)",
                    "Left Arm Gesture (Keep Right Arm Swing)",
                };
                // 1. Partial-Body Overlay Layer (BlendingJob::Layer::joint_weights)
                int pMaskIdx = static_cast<int>(ctrl.ozzPartialMask);
                if (ImGui::Combo("Partial Mask##OzzM52", &pMaskIdx, kMaskLabels, static_cast<int>(std::size(kMaskLabels)))) {
                    ctrl.ozzPartialMask = static_cast<render::CharacterOzzPartialMask>(pMaskIdx);
                    ctrlChanged = true;
                }
                if (ctrl.ozzPartialMask != render::CharacterOzzPartialMask::Off) {
                    std::string pPreview = ctrl.ozzPartialClipName.empty() ? std::string("(none)") : ctrl.ozzPartialClipName;
                    for (const auto& dc : discoveredAnimationClips_) {
                        if (dc.name == ctrl.ozzPartialClipName) {
                            pPreview = dc.label;
                            break;
                        }
                    }
                    if (ImGui::BeginCombo("Overlay Clip##OzzM52", pPreview.c_str())) {
                        for (const auto& dc : discoveredAnimationClips_) {
                            const bool sel = (dc.name == ctrl.ozzPartialClipName);
                            if (ImGui::Selectable(dc.label.c_str(), sel)) {
                                ctrl.ozzPartialClipName = dc.name;
                                ctrlChanged = true;
                            }
                            if (sel) { ImGui::SetItemDefaultFocus(); }
                        }
                        ImGui::EndCombo();
                    }
                    ctrlChanged |= ImGui::SliderFloat("Overlay Weight##OzzM52", &ctrl.ozzPartialWeight, 0.0f, 1.0f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Overlay Speed##OzzM52", &ctrl.ozzPartialPlaybackSpeed, 0.25f, 2.50f, "%.2fx");
                    ctrlChanged |= ImGui::Checkbox("Loop Overlay##OzzM52", &ctrl.ozzPartialLoop);
                    ImGui::SameLine();
                    ImGui::TextDisabled("Masked: %u joints", st.ozzPartialMaskedJointCount);
                }

                // 2. True Additive Clip Layer (AdditiveAnimationBuilder + BlendingJob::additive_layers)
                ImGui::Separator();
                ctrlChanged |= ImGui::Checkbox("Additive Delta Layer##OzzM52", &ctrl.ozzAdditiveLayerEnabled);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Auto-bakes sibling .additive.ozz via ozz::AdditiveAnimationBuilder and blends via BlendingJob::additive_layers.");
                }
                if (ctrl.ozzAdditiveLayerEnabled) {
                    std::string aPreview = ctrl.ozzAdditiveClipName.empty() ? std::string("(none)") : ctrl.ozzAdditiveClipName;
                    for (const auto& dc : discoveredAnimationClips_) {
                        if (dc.name == ctrl.ozzAdditiveClipName) {
                            aPreview = dc.label;
                            break;
                        }
                    }
                    if (ImGui::BeginCombo("Additive Clip##OzzM52", aPreview.c_str())) {
                        for (const auto& dc : discoveredAnimationClips_) {
                            const bool sel = (dc.name == ctrl.ozzAdditiveClipName);
                            if (ImGui::Selectable(dc.label.c_str(), sel)) {
                                ctrl.ozzAdditiveClipName = dc.name;
                                ctrlChanged = true;
                            }
                            if (sel) { ImGui::SetItemDefaultFocus(); }
                        }
                        ImGui::EndCombo();
                    }
                    int aMaskIdx = static_cast<int>(ctrl.ozzAdditiveMask);
                    if (ImGui::Combo("Additive Mask##OzzM52", &aMaskIdx, kMaskLabels, static_cast<int>(std::size(kMaskLabels)))) {
                        ctrl.ozzAdditiveMask = static_cast<render::CharacterOzzPartialMask>(aMaskIdx);
                        ctrlChanged = true;
                    }
                    ctrlChanged |= ImGui::SliderFloat("Additive Weight##OzzM52", &ctrl.ozzAdditiveWeight, 0.0f, 1.0f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Additive Speed##OzzM52", &ctrl.ozzAdditivePlaybackSpeed, 0.25f, 2.50f, "%.2fx");
                }

                // 3. Industrial ozz IK Jobs (IKTwoBoneJob Soften + IKAimJob Multi-Joint Chain)
                ImGui::Separator();
                ctrlChanged |= ImGui::Checkbox("ozz::IKTwoBoneJob (Knee Anti-Pop)##OzzM52", &ctrl.ozzTwoBoneIkEnabled);
                if (ctrl.ozzTwoBoneIkEnabled) {
                    ImGui::SameLine();
                    ImGui::TextDisabled(st.ozzTwoBoneIkActive ? "[L:%s R:%s]" : "[Standby]",
                        st.ozzLeftLegIkReached ? "OK" : "Soft",
                        st.ozzRightLegIkReached ? "OK" : "Soft");
                    ctrlChanged |= ImGui::SliderFloat("Knee Soften##OzzM52", &ctrl.ozzLegIkSoften, 0.85f, 1.00f, "%.3f");
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("1.0 = hard lock; 0.96-0.98 = smooth knee deceleration near full extension to eliminate pop.");
                    }
                }
                ctrlChanged |= ImGui::Checkbox("ozz::IKAimJob (Head->Neck->Spine2)##OzzM52", &ctrl.ozzAimIkEnabled);
                if (ctrl.ozzAimIkEnabled) {
                    ImGui::SameLine();
                    ImGui::TextDisabled(st.ozzAimIkActive ? (st.ozzAimIkReached ? "[Locked]" : "[Clamped]") : "[Standby]");
                }

                // 4. M5.3 Foot-Locking (Anti-Slide), Pelvis Drop Compensation & Ankle Floor Alignment
                ImGui::Separator();
                ctrlChanged |= ImGui::Checkbox("Foot-Locking Anti-Slide (M5.3)##OzzM53", &ctrl.ozzFootLockEnabled);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "Hysteresis XZ foot-locking during turns/transitions/idle + vertical stance floor-lock & pelvis drop compensation.");
                }
                if (ctrl.ozzFootLockEnabled) {
                    ImGui::SameLine();
                    ImGui::TextDisabled("[L:%.0f%% R:%.0f%% Drop:%.1fmm]",
                        st.ozzLeftFootLockWeight * 100.0f,
                        st.ozzRightFootLockWeight * 100.0f,
                        st.ozzPelvisDropMeters * 1000.0f);
                    ctrlChanged |= ImGui::SliderFloat("Foot-Lock Weight##OzzM53", &ctrl.ozzFootLockWeight, 0.0f, 1.0f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Max Pelvis Drop##OzzM53", &ctrl.ozzFootPelvisDropMaxM, 0.0f, 0.07f, "%.3f m");
                }
                ctrlChanged |= ImGui::Checkbox("Ankle Floor Alignment & Toe Guard##OzzM53", &ctrl.ozzFootAnkleAlignEnabled);
                if (ctrl.ozzFootAnkleAlignEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Ankle Align Strength##OzzM53", &ctrl.ozzFootAnkleAlignStrength, 0.0f, 1.0f, "%.2f");
                }

                // 4.5 M5.4A World Root Motion, Walk/Run 100% World XZ Foot-Locking & Path Choreography
                ImGui::Separator();
                ImGui::TextDisabled("World Root Motion & Path Choreography (M5.4A):");
                static constexpr const char* kRootMotionLabels[] = {
                    "In-Place (Treadmill)",
                    "Free World Locomotion (Stride-Matched)",
                    "Runway Catwalk (Out & Back + 180 Pivot)",
                    "Circular Showcase (Closed-Loop Patrol)",
                };
                int rmIdx = static_cast<int>(ctrl.rootMotionMode);
                if (ImGui::Combo("Root Motion Mode##OzzM54", &rmIdx, kRootMotionLabels, static_cast<int>(std::size(kRootMotionLabels)))) {
                    const auto newMode = static_cast<render::CharacterRootMotionMode>(rmIdx);
                    rig->setRootMotionMode(newMode, /*resetOrigin=*/(newMode == render::CharacterRootMotionMode::InPlace));
                    ctrl = rig->controls();
                    applyCharacterCameraControls(/*cameraCut=*/false);
                    viewportPreviewNeedsRender_ = true;
                }
                if (ctrl.rootMotionMode != render::CharacterRootMotionMode::InPlace) {
                    ImGui::TextDisabled("Pos: (%+.2f, %+.2f) m | Yaw: %+.0f deg | v=%.2f m/s | Dist: %.1f m",
                        st.rootWorldPosition.x,
                        st.rootWorldPosition.z,
                        st.rootWorldHeadingYawDeg,
                        st.rootWorldSpeedMps,
                        st.rootTotalDistanceMeters);
                    if (!st.rootPathPhaseLabel.empty()) {
                        ImGui::TextDisabled("Path: %s | SMP Trail: %.1f mm | 3BA: %.1f mm",
                            st.rootPathPhaseLabel.c_str(),
                            st.lastSmpHemTrailMm,
                            st.lastSoftBodyDispMm);
                    }
                    if (ImGui::Button("Reset Origin (0,0)##OzzM54")) {
                        rig->resetRootMotionPose();
                        applyCharacterCameraControls(/*cameraCut=*/true);
                        viewportPreviewNeedsRender_ = true;
                    }
                    ctrlChanged |= ImGui::SliderFloat("Stride Speed Scale##OzzM54", &ctrl.rootMotionSpeedScale, 0.25f, 2.00f, "%.2fx");
                    if (ctrl.rootMotionMode == render::CharacterRootMotionMode::RunwayCatwalk) {
                        ctrlChanged |= ImGui::SliderFloat("Runway Span##OzzM54", &ctrl.rootMotionRunwayLengthM, 1.5f, 8.0f, "%.2f m");
                        ctrlChanged |= ImGui::SliderFloat("Front Pose Hold##OzzM54", &ctrl.rootMotionTurnHoldSec, 0.5f, 5.0f, "%.1f s");
                    } else if (ctrl.rootMotionMode == render::CharacterRootMotionMode::CircularShowcase) {
                        ctrlChanged |= ImGui::SliderFloat("Circle Radius##OzzM54", &ctrl.rootMotionCircleRadiusM, 0.75f, 3.5f, "%.2f m");
                        ImGui::SameLine();
                        ctrlChanged |= ImGui::Checkbox("Clockwise##OzzM54", &ctrl.rootMotionCircleClockwise);
                    }
                }

                // 4.6 M5.4B Slope / Stairs Terrain Adaptation, Pelvis Drop & 3D Ankle Normal Alignment
                ImGui::Separator();
                ImGui::TextDisabled("Slope & Stairs Terrain Adaptation (M5.4B):");
                ctrlChanged |= ImGui::Checkbox("Enable Terrain Foot Adaptation##OzzM54B", &ctrl.terrainAdaptationEnabled);
                if (ctrl.terrainAdaptationEnabled) {
                    static constexpr const char* kTerrainModeLabels[] = {
                        "Flat Studio Floor (Y=0)",
                        "Auto Scene Mesh / HeightField",
                        "Runway Ramp (14 deg) & 5-Step Stairs",
                        "Gentle Rolling Hill (Multi-Axis)",
                    };
                    int tmIdx = static_cast<int>(ctrl.terrainMode);
                    if (ImGui::Combo("Terrain Source##OzzM54B", &tmIdx, kTerrainModeLabels, static_cast<int>(std::size(kTerrainModeLabels)))) {
                        ctrl.terrainMode = static_cast<render::CharacterTerrainMode>(tmIdx);
                        ctrlChanged = true;
                    }
                    ctrlChanged |= ImGui::SliderFloat("3D Normal Align##OzzM54B", &ctrl.terrainNormalAlignStrength, 0.0f, 1.0f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Max Walkable Slope##OzzM54B", &ctrl.terrainMaxSlopeDeg, 10.0f, 45.0f, "%.0f deg");
                    ctrlChanged |= ImGui::SliderFloat("Terrain Pelvis Drop##OzzM54B", &ctrl.terrainMaxPelvisDropM, 0.03f, 0.24f, "%.3f m");
                    ImGui::TextDisabled("State: %s | Walkable Tris: %u | RootY: %+.3fm",
                        st.terrainAdaptationActive ? "ACTIVE" : "Flat",
                        st.terrainWalkableTriCount,
                        st.terrainRootGroundY);
                    if (st.terrainAdaptationActive) {
                        ImGui::TextDisabled("Ground L:%+.3fm R:%+.3fm | Pitch L:%+.1f R:%+.1f | Roll L:%+.1f R:%+.1f",
                            st.terrainLeftFootGroundY,
                            st.terrainRightFootGroundY,
                            st.terrainLeftSlopePitchDeg,
                            st.terrainRightSlopePitchDeg,
                            st.terrainLeftSlopeRollDeg,
                            st.terrainRightSlopeRollDeg);
                        ImGui::TextDisabled("Foot Height Err: %.2f mm | Pelvis Drop: %.1f mm",
                            st.terrainMaxFootHeightErrMm,
                            st.ozzPelvisDropMeters * 1000.0f);
                    }
                }

                // 4.7 M5.4C Dual-Arm ozz::IKTwoBoneJob, Stage Handrail Sliding Contact & Handheld Props
                ImGui::Separator();
                ImGui::TextDisabled("Dual-Arm IK, Handrail Contact & Handheld Props (M5.4C):");
                ctrlChanged |= ImGui::Checkbox("Enable Dual-Arm IK & Props##OzzM54C", &ctrl.handIkEnabled);
                if (ctrl.handIkEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Elbow Anti-Pop Soften##OzzM54C", &ctrl.armIkSoften, 0.85f, 1.0f, "%.3f");
                    ctrlChanged |= ImGui::SliderFloat("Clavicle Shoulder Lead##OzzM54C", &ctrl.armClavicleLeadWeight, 0.0f, 0.45f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("ForearmTwist 1/2 Share##OzzM54C", &ctrl.forearmTwistDistribution, 0.0f, 1.0f, "%.2f");

                    ctrlChanged |= ImGui::Checkbox("Auto Stage Brass Handrail Glide##OzzM54C", &ctrl.handrailContactEnabled);
                    if (ctrl.handrailContactEnabled) {
                        ctrlChanged |= ImGui::SliderFloat("Handrail IK Weight##OzzM54C", &ctrl.handrailContactWeight, 0.0f, 1.0f, "%.2f");
                    }

                    static constexpr const char* kPropLabels[] = {
                        "None (Free Hands)",
                        "Filigree Brass Lantern (Right Hand)",
                        "Filigree Brass Lantern (Left Hand)",
                        "Ceremonial Gold Staff (Right Hand)",
                        "Ceremonial Gold Staff (Two-Handed IK)",
                    };
                    int propIdx = static_cast<int>(ctrl.handheldPropPreset);
                    if (ImGui::Combo("Handheld Prop##OzzM54C", &propIdx, kPropLabels, static_cast<int>(std::size(kPropLabels)))) {
                        ctrl.handheldPropPreset = static_cast<render::CharacterHandheldPropPreset>(propIdx);
                        ctrlChanged = true;
                    }
                    if (ctrl.handheldPropPreset == render::CharacterHandheldPropPreset::BrassLanternRight ||
                        ctrl.handheldPropPreset == render::CharacterHandheldPropPreset::BrassLanternLeft) {
                        ctrlChanged |= ImGui::Checkbox("2-DOF Gravity Pendulum##OzzM54C", &ctrl.propPendulumEnabled);
                        if (ctrl.propPendulumEnabled) {
                            ctrlChanged |= ImGui::SliderFloat("Pendulum Sway Gain##OzzM54C", &ctrl.propPendulumAmplitude, 0.0f, 2.0f, "%.2fx");
                        }
                    } else if (ctrl.handheldPropPreset == render::CharacterHandheldPropPreset::CeremonialStaffTwoHand) {
                        ctrlChanged |= ImGui::Checkbox("Secondary Arm Collar IK##OzzM54C", &ctrl.propTwoHandedIkEnabled);
                    }

                    ctrlChanged |= ImGui::Checkbox("World 3D Reach Target##OzzM54C", &ctrl.worldReachEnabled);
                    if (ctrl.worldReachEnabled) {
                        int reachHand = ctrl.worldReachRightHand ? 1 : 0;
                        if (ImGui::RadioButton("Left Arm##ReachM54C", &reachHand, 0)) { ctrl.worldReachRightHand = false; ctrlChanged = true; }
                        ImGui::SameLine();
                        if (ImGui::RadioButton("Right Arm##ReachM54C", &reachHand, 1)) { ctrl.worldReachRightHand = true; ctrlChanged = true; }
                        float tgt[3] = {ctrl.worldReachTargetPos.x, ctrl.worldReachTargetPos.y, ctrl.worldReachTargetPos.z};
                        if (ImGui::SliderFloat3("Reach XYZ (m)##OzzM54C", tgt, -1.5f, 2.2f, "%.3f")) {
                            ctrl.worldReachTargetPos = float3(tgt[0], tgt[1], tgt[2]);
                            ctrlChanged = true;
                        }
                        ctrlChanged |= ImGui::SliderFloat("Reach IK Weight##OzzM54C", &ctrl.worldReachWeight, 0.0f, 1.0f, "%.2f");
                        ctrlChanged |= ImGui::Checkbox("Glance Gaze Toward Target##OzzM54C", &ctrl.worldReachGazeGlance);
                    }

                    const char* railSideStr = (st.handrailActiveSide == 0) ? "LEFT" : (st.handrailActiveSide == 1 ? "RIGHT" : "Idle");
                    ImGui::TextDisabled("Handrail: %s (%s) | Props: %s%s",
                        st.handrailDetected ? (st.handrailContactActive ? "ACTIVE" : "Ready") : "None",
                        railSideStr,
                        st.hasLanternProp ? "Lantern " : "",
                        st.hasStaffProp ? "Staff" : (st.hasLanternProp ? "" : "None"));
                    if (st.handIkActive) {
                        ImGui::TextDisabled("Arm L: w=%.2f err=%.2fmm twist=%+.1fd | R: w=%.2f err=%.2fmm twist=%+.1fd",
                            st.leftArmIkWeight, st.leftHandTargetErrMm, st.leftForearmTwistDeg,
                            st.rightArmIkWeight, st.rightHandTargetErrMm, st.rightForearmTwistDeg);
                        if (st.propAttachedActive) {
                            ImGui::TextDisabled("Prop Attached | Pendulum: %.1fd | 2nd Grip Err: %.2f mm",
                                st.propPendulumSwingDeg, st.propSecondaryGripErrMm);
                        }
                    }
                }

                // 4.8 M5.5A Full-Body Inertial COM Posture, Stride/Orientation Warping & Auto Turn-in-Place
                ImGui::Separator();
                ImGui::TextDisabled("Inertial COM Posture, Warping & Turn-in-Place (M5.5A):");
                ctrlChanged |= ImGui::Checkbox("Inertial COM & Spine Lean##OzzM55A", &ctrl.inertialPostureEnabled);
                if (ctrl.inertialPostureEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Inertial Strength##OzzM55A", &ctrl.inertialPostureStrength, 0.0f, 2.0f, "%.2fx");
                    ctrlChanged |= ImGui::SliderFloat("Max Pitch Lean##OzzM55A", &ctrl.inertialMaxPitchDeg, 4.0f, 24.0f, "%.1f deg");
                    ctrlChanged |= ImGui::SliderFloat("Max Curve Bank##OzzM55A", &ctrl.inertialMaxBankDeg, 4.0f, 28.0f, "%.1f deg");
                    ctrlChanged |= ImGui::SliderFloat("Slope Lean Gain##OzzM55A", &ctrl.inertialSlopeLeanGain, 0.0f, 1.0f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Prop Counter-Balance##OzzM55A", &ctrl.inertialPropCounterGain, 0.0f, 2.0f, "%.2fx");
                }
                ctrlChanged |= ImGui::Checkbox("Stride Warping (Speed-Matched)##OzzM55A", &ctrl.strideWarpingEnabled);
                if (ctrl.strideWarpingEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Stride Warp Strength##OzzM55A", &ctrl.strideWarpStrength, 0.0f, 1.0f, "%.2f");
                }
                ctrlChanged |= ImGui::Checkbox("Orientation Warping (Curve S-Twist)##OzzM55A", &ctrl.orientationWarpingEnabled);
                if (ctrl.orientationWarpingEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Max Orient Lead Yaw##OzzM55A", &ctrl.orientationWarpMaxDeg, 0.0f, 35.0f, "%.1f deg");
                }
                ctrlChanged |= ImGui::Checkbox("Auto Turn-in-Place (Idle Camera Orbit)##OzzM55A", &ctrl.turnInPlaceEnabled);
                if (ctrl.turnInPlaceEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Turn Trigger Yaw##OzzM55A", &ctrl.turnInPlaceTriggerDeg, 35.0f, 110.0f, "%.0f deg");
                    ctrlChanged |= ImGui::SliderFloat("Turn Dwell Hold##OzzM55A", &ctrl.turnInPlaceDwellSec, 0.05f, 1.50f, "%.2f s");
                }
                ImGui::TextDisabled("Lean Pitch: %+.1fd | Bank: %+.1fd | Slope: %+.1fd | COM: %.1fmm",
                    st.inertialLeanPitchDeg, st.inertialBankRollDeg,
                    st.inertialSlopePitchDeg, st.inertialComShiftMm);
                ImGui::TextDisabled("Accel: %+.2f | Lat: %+.2f m/s2 | Stride: %.2fx | Orient: %+.1fd",
                    st.inertialAccelFwdMps2, st.inertialCentripetalLatMps2,
                    st.strideWarpEffectiveScale, st.orientationWarpYawDeg);
                ImGui::TextDisabled("Turn-in-Place: %s | CamErr: %+.1fd | Pivots: %u",
                    st.turnInPlaceActive ? "PIVOTING" : (ctrl.turnInPlaceEnabled ? "Armed" : "Off"),
                    st.turnInPlaceYawErrDeg, st.turnInPlaceTriggerCount);

                // 4.9 M5.5B World Prop Pickup / Carry / Place & Hand-to-Hand Transfer State Machine
                ImGui::Separator();
                ImGui::TextDisabled("World Prop Pickup, Transfer & Placement (M5.5B):");
                static constexpr const char* kPropInteractLabels[] = {
                    "Off (Manual M5.4C Prop)",
                    "Deliver A -> B (Ramp + Auto Transfer + Rail)",
                    "Deliver B -> C (Ramp Down + 5-Step Stairs)",
                    "Round-Trip Autonomous Patrol (A -> B -> C -> A)",
                    "Pickup & Carry (From Source Pedestal)",
                    "Two-Hand Transfer Loop (Right <-> Left)",
                };
                int piIdx = static_cast<int>(ctrl.propInteractMode);
                if (ImGui::Combo("Prop Interaction##OzzM55B", &piIdx, kPropInteractLabels, static_cast<int>(std::size(kPropInteractLabels)))) {
                    rig->setPropInteractMode(static_cast<render::CharacterPropInteractMode>(piIdx), /*restart=*/true);
                    ctrl = rig->controls();
                    ctrlChanged = true;
                }
                if (ctrl.propInteractMode != render::CharacterPropInteractMode::Off) {
                    ctrlChanged |= ImGui::Checkbox("Auto Hand-to-Hand Rail Transfer##OzzM55B", &ctrl.propInteractAutoHandTransfer);
                    ctrlChanged |= ImGui::Checkbox("Prefer Right Hand Pickup##OzzM55B", &ctrl.propInteractPreferredHandRight);
                    ctrlChanged |= ImGui::Checkbox("Gaze Focus On Pedestal/Lantern##OzzM55B", &ctrl.propInteractGazeLock);
                    ctrlChanged |= ImGui::SliderFloat("Interaction Tempo##OzzM55B", &ctrl.propInteractSpeedScale, 0.5f, 2.0f, "%.2fx");
                    ctrlChanged |= ImGui::SliderFloat("Reach Spine Bend##OzzM55B", &ctrl.propInteractSpineBendDeg, 0.0f, 20.0f, "%.1f deg");
                    if (ImGui::Button("Swap Prop Hand Now##OzzM55B")) {
                        rig->triggerPropHandTransfer();
                        viewportPreviewNeedsRender_ = true;
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Restart Task##OzzM55B")) {
                        rig->setPropInteractMode(ctrl.propInteractMode, /*restart=*/true);
                        viewportPreviewNeedsRender_ = true;
                    }
                    const char* handStr = (st.propCarryHandSide == 0) ? "LEFT" : (st.propCarryHandSide == 1 ? "RIGHT" : "On Pedestal");
                    ImGui::TextDisabled("Phase: %s | Hand: %s | Pedestals: %s",
                        st.propInteractPhaseLabel.c_str(), handStr, st.propPedestalsDetected ? "3 Ready" : "Analytical");
                    ImGui::TextDisabled("Handoff Jump: %.2f mm | Place Err: %.2f mm | Done: %u | Swaps: %u",
                        st.propLastHandoffJumpMm, st.propLastPlaceErrorMm,
                        st.propInteractDeliveryCount, st.propInteractTransferCount);
                }

                // 4.10 M6.1 / M6.2 / M6.3 Implementation-Agnostic Motion Synthesis, Classic MM & Neural Learned MM
                ImGui::Separator();
                ImGui::TextDisabled("Motion Synthesis, Motion Matching & Neural LMM (M6.1 - M6.3):");
                {
                    static constexpr const char* kBackendLabels[] = {
                        "M6.1 State-Machine Adapter (ozz + Dead Blend)",
                        "M6.2 Classic Motion Matching (SIMD AABB + 8-Way DB)",
                        "M6.3 Learned Motion Matching (Neural AVX2/FMA)",
                    };
                    int bkIdx = 0;
                    if (ctrl.motionBackendKind == render::CharacterMotionBackendKind::ClassicMotionMatching) {
                        bkIdx = 1;
                    } else if (ctrl.motionBackendKind == render::CharacterMotionBackendKind::LearnedMotionMatching) {
                        bkIdx = 2;
                    }
                    const bool anyAdvancedBackend = st.motionDbLoaded || st.lmmModelLoaded;
                    if (!anyAdvancedBackend) {
                        ImGui::BeginDisabled();
                    }
                    if (ImGui::Combo("Synthesis Backend##OzzM62", &bkIdx, kBackendLabels, static_cast<int>(std::size(kBackendLabels)))) {
                        render::CharacterMotionBackendKind nextBk = render::CharacterMotionBackendKind::StateMachineAdapter;
                        if (bkIdx == 1 && st.motionDbLoaded) {
                            nextBk = render::CharacterMotionBackendKind::ClassicMotionMatching;
                        } else if (bkIdx == 2 && st.lmmModelLoaded) {
                            nextBk = render::CharacterMotionBackendKind::LearnedMotionMatching;
                        }
                        (void)rig->selectMotionSynthesisBackendKind(nextBk, /*resetPose=*/false);
                        ctrl = rig->controls();
                        ctrlChanged = true;
                    }
                    if (!anyAdvancedBackend) {
                        ImGui::EndDisabled();
                        ImGui::TextDisabled("MotionDB / NeuralLMM: Not Found (using M6.1 Adapter)");
                    } else {
                        if (st.motionDbLoaded) {
                            ImGui::TextDisabled("MotionDB: %u segs / %u frames (%u searchable)",
                                st.motionDbClipCount, st.motionDbFrameCount, st.motionDbSearchableFrames);
                        }
                        if (st.lmmModelLoaded) {
                            ImGui::TextDisabled("NeuralLMM: %.2f MiB | %s | Train: %.2f deg / %.2f mm",
                                static_cast<double>(st.lmmTotalWeightBytes) / (1024.0 * 1024.0),
                                st.lmmRuntimeName.c_str(),
                                st.lmmTrainedRotErrDeg,
                                st.lmmTrainedFootErrMm);
                        } else {
                            ImGui::TextDisabled("NeuralLMM (.mclmm.json): Not Found");
                        }
                    }
                }
                if ((st.motionDbLoaded && ctrl.motionBackendKind == render::CharacterMotionBackendKind::ClassicMotionMatching) ||
                    (st.lmmModelLoaded && ctrl.motionBackendKind == render::CharacterMotionBackendKind::LearnedMotionMatching)) {
                    const bool isLmmSelected = (ctrl.motionBackendKind == render::CharacterMotionBackendKind::LearnedMotionMatching);
                    static constexpr const char* kStyleLabels[] = {
                        "Auto (All Styles)",
                        "SQ 8-Way Feminine",
                        "Female Runway",
                        "Goetia Arcane",
                        "Vanargand II Agile",
                        "Leviathan II Heroic",
                    };
                    if (!isLmmSelected || !ctrl.lmmStyleMorphEnabled) {
                        int stIdx = static_cast<int>(ctrl.motionMatchingStyle);
                        if (ImGui::Combo("Locomotion Style##OzzM62", &stIdx, kStyleLabels, static_cast<int>(std::size(kStyleLabels)))) {
                            ctrl.motionMatchingStyle = static_cast<render::CharacterMotionStyle>(stIdx);
                            ctrlChanged = true;
                        }
                    }
                    if (isLmmSelected) {
                        ctrlChanged |= ImGui::Checkbox("Continuous 5-Style Neural Morph##OzzM63", &ctrl.lmmStyleMorphEnabled);
                        if (ctrl.lmmStyleMorphEnabled) {
                            static constexpr const char* kMorphNames[render::kLmmStyleDim] = {
                                "SQ 8-Way", "Runway", "Goetia", "Vanargand", "Leviathan"
                            };
                            for (size_t si = 0u; si < render::kLmmStyleDim; ++si) {
                                char idBuf[64];
                                std::snprintf(idBuf, sizeof(idBuf), "%s Weight##LmmS%zu", kMorphNames[si], si);
                                ctrlChanged |= ImGui::SliderFloat(idBuf, &ctrl.lmmStyleWeights[si], 0.0f, 1.0f, "%.2f");
                            }
                            if (ImGui::SmallButton("Runway+Vanargand 50/50##LmmMix1")) {
                                ctrl.lmmStyleWeights = {0.0f, 0.5f, 0.0f, 0.5f, 0.0f};
                                ctrlChanged = true;
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Goetia+Leviathan 50/50##LmmMix2")) {
                                ctrl.lmmStyleWeights = {0.0f, 0.0f, 0.5f, 0.0f, 0.5f};
                                ctrlChanged = true;
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Equal 5-Style##LmmMix3")) {
                                ctrl.lmmStyleWeights = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
                                ctrlChanged = true;
                            }
                        }
                        ctrlChanged |= ImGui::SliderFloat("Manifold Anchor Rate##OzzM63", &ctrl.lmmManifoldAnchorRate, 0.02f, 0.40f, "%.2f");
                    }
                    ctrlChanged |= ImGui::SliderFloat("Trajectory Weight##OzzM62", &ctrl.motionMatchingTrajectoryWeight, 0.25f, 3.0f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Pose Weight##OzzM62", &ctrl.motionMatchingPoseWeight, 0.25f, 3.0f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Continuation Bias##OzzM62", &ctrl.motionMatchingContinuationBias, 0.0f, 0.70f, "%.2f");
                    float searchMs = ctrl.motionMatchingSearchIntervalSec * 1000.0f;
                    if (ImGui::SliderFloat("Search / Project Cadence##OzzM62", &searchMs, 16.0f, 200.0f, "%.0f ms")) {
                        ctrl.motionMatchingSearchIntervalSec = searchMs * 0.001f;
                        ctrlChanged = true;
                    }
                    if (!isLmmSelected) {
                        ctrlChanged |= ImGui::Checkbox("Allow 8-Way Agile Dodge Matching##OzzM62", &ctrl.motionMatchingAllowDodge);
                        ImGui::TextDisabled("Matched: %s @ %.2fs | Cost: %.2f | Pruned: %.1f%% | Search: %.1f us | Sw: %u",
                            st.motionMatchedClipName.empty() ? "-" : st.motionMatchedClipName.c_str(),
                            st.motionMatchedClipTimeSec,
                            st.motionSynthesisCost,
                            st.motionLastPrunedPct,
                            st.motionLastSearchUs,
                            st.motionClipSwitchCount);
                    } else {
                        ImGui::TextDisabled("LMM Timing: Decomp %.1f us | Step %.1f us | Proj %.1f us | Projs: %u | Cuts: %u",
                            st.lmmLastDecompUs,
                            st.lmmLastStepperUs,
                            st.lmmLastProjectorUs,
                            st.lmmProjectionCount,
                            st.lmmDeadBlendCutCount);
                    }
                }
                ctrlChanged |= ImGui::Checkbox("SoA Dead Blending (Orangeduck Momentum)##OzzM61", &ctrl.deadBlendingEnabled);
                if (ctrl.deadBlendingEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Dead Blend Halflife##OzzM61", &ctrl.deadBlendHalflifeSec, 0.03f, 0.30f, "%.3f s");
                    ctrlChanged |= ImGui::SliderFloat("Dead Blend Window##OzzM61", &ctrl.deadBlendDurationSec, 0.08f, 0.55f, "%.2f s");
                    ImGui::TextDisabled("Dead Blend: %s | Cuts: %u | Residual: %.2f deg | %.1f us/f",
                        st.deadBlendingActive ? "ACTIVE" : "idle",
                        st.deadBlendCutCount, st.deadBlendMaxResidualDeg, st.deadBlendEvalUs);
                }
                static constexpr const char* kMotionCtrlLabels[] = {
                    "Off (Scripted / Manual)",
                    "Third-Person Play (WASD / Gamepad)",
                    "Strafe Lock-On (Face Camera)",
                    "Auto Trajectory Demo (Figure-8 / 180 Cuts)",
                };
                int mcIdx = static_cast<int>(ctrl.motionControlMode);
                if (ImGui::Combo("Motion Control Mode##OzzM61", &mcIdx, kMotionCtrlLabels, static_cast<int>(std::size(kMotionCtrlLabels)))) {
                    const auto nextMode = static_cast<render::CharacterMotionControlMode>(mcIdx);
                    rig->setMotionControlMode(nextMode, /*resetPose=*/false);
                    ctrl = rig->controls();
                    ctrlChanged = true;
                    if (nextMode == render::CharacterMotionControlMode::Off && characterPlayControlMode_) {
                        setCharacterPlayControlMode(false);
                    }
                }
                if (ImGui::Button(characterPlayControlMode_
                        ? "Exit Interactive Play Mode [Esc]##OzzM61"
                        : "Enter Interactive Play Mode (WASD / Gamepad) [F4]##OzzM61")) {
                    setCharacterPlayControlMode(!characterPlayControlMode_);
                    ctrl = rig->controls();
                }
                if (ctrl.motionControlMode != render::CharacterMotionControlMode::Off) {
                    ctrlChanged |= ImGui::Checkbox("3D Predicted Trajectory Overlay##OzzM61", &ctrl.motionControlDebugTrajectory);
                    ctrlChanged |= ImGui::Checkbox("Clamp Inside Stage & Pedestals##OzzM61", &ctrl.motionControlStageBoundsClamp);
                    ctrlChanged |= ImGui::SliderFloat("Walk / Run Speed##OzzM61", &ctrl.motionControlRunSpeedMps, 1.50f, 3.80f, "%.2f m/s");
                    ctrlChanged |= ImGui::SliderFloat("Spring Pos Halflife##OzzM61", &ctrl.motionControlPosHalflifeSec, 0.06f, 0.55f, "%.2f s");
                    ctrlChanged |= ImGui::SliderFloat("Spring Rot Halflife##OzzM61", &ctrl.motionControlRotHalflifeSec, 0.05f, 0.45f, "%.2f s");
                    ctrlChanged |= ImGui::SliderFloat("Max Sim->Root Clamp##OzzM61", &ctrl.motionControlRootClampM, 0.04f, 0.35f, "%.2f m");
                    ImGui::TextDisabled("Gait: %s (%.2f m/s) | Sim->Root Lag: %.1f mm | Gamepad: %s | Backend: %.1f us",
                        render::characterMotionGaitLabel(st.motionControlGait),
                        std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z),
                        st.simToRootLagMm,
                        st.motionControlGamepadConnected ? "Connected" : "None",
                        st.motionSynthesisEvalUs);
                }

                // 5. M5.3 Batch Offline .ozz + .additive.ozz Pre-Bake
                ImGui::Separator();
                if (ImGui::Button("Pre-Bake All .ozz + .additive.ozz##OzzM53")) {
                    const auto bakeSum = rig->prebakeAllDiscoveredOzzClips(/*includeAdditive=*/true, /*forceRebuild=*/false);
                    const double pct = (bakeSum.totalSourceBytes > 0u)
                        ? (100.0 * static_cast<double>(bakeSum.totalBaseOzzBytes) / static_cast<double>(bakeSum.totalSourceBytes))
                        : 0.0;
                    char msgBuf[256];
                    std::snprintf(msgBuf, sizeof(msgBuf),
                        "Pre-baked %u clips in %.0fms | Base: %u hit/%u new (%.1f KiB, %.1f%%) | Add: %u hit/%u new (%.1f KiB)",
                        bakeSum.totalClips, bakeSum.elapsedMs,
                        bakeSum.baseCacheHits, bakeSum.baseNewlyBaked,
                        static_cast<double>(bakeSum.totalBaseOzzBytes) / 1024.0, pct,
                        bakeSum.additiveCacheHits, bakeSum.additiveNewlyBaked,
                        static_cast<double>(bakeSum.totalAdditiveOzzBytes) / 1024.0);
                    animationClipStatus_ = msgBuf;
                    viewportPreviewNeedsRender_ = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Batch-bakes all discovered .mcanim.bin clips into sibling .ozz and .additive.ozz caches on disk.");
                }
                ImGui::TreePop();
            }
        }
        ctrlChanged |= ImGui::SliderFloat("Playback Speed##AnimSM", &ctrl.clipPlaybackSpeed, 0.10f, 2.50f, "%.2fx");

        if (!discoveredAnimationClips_.empty() && ImGui::TreeNode("State Clip Bindings##AnimSM")) {
            for (size_t si = 0u; si < render::kCharacterAnimStateCount; ++si) {
                const auto sId = static_cast<render::CharacterAnimStateId>(si);
                const std::string curBind = rig->animStateClipBinding(sId);
                std::string previewLabel = curBind.empty() ? std::string("(auto)") : curBind;
                for (const auto& dc : discoveredAnimationClips_) {
                    if (dc.name == curBind) {
                        previewLabel = dc.label;
                        break;
                    }
                }
                ImGui::PushID(static_cast<int>(si) + 4700);
                if (ImGui::BeginCombo(render::characterAnimStateDisplayName(sId), previewLabel.c_str())) {
                    for (const auto& dc : discoveredAnimationClips_) {
                        const bool selected = (dc.name == curBind);
                        if (ImGui::Selectable(dc.label.c_str(), selected)) {
                            std::string bindErr;
                            (void)rig->setAnimStateClipBinding(sId, dc.name, &bindErr);
                            viewportPreviewNeedsRender_ = true;
                        }
                        if (selected) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    ImGui::EndCombo();
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
    }
    ImGui::EndDisabled();

    // =========================================================================
    // M4.1 Skyrim SE 64-bit .hkx (.mcanim.bin) Animation Library & Playback
    // =========================================================================
    ImGui::BeginDisabled(!ctrl.enabled);
    if (ImGui::CollapsingHeader("Skyrim HKX Animations (M4.1)")) {
        ensureDiscoveredAnimationClips();
        ImGui::TextDisabled("Local OAR Clips (%zu):", discoveredAnimationClips_.size());
        ImGui::SameLine();
        if (ImGui::SmallButton("Refresh##HkxClips")) {
            animationClipsDiscovered_ = false;
            ensureDiscoveredAnimationClips();
        }
        if (st.hasLoadedClip) {
            ImGui::SameLine();
            if (ImGui::SmallButton("Return to Studio Pose##HkxClips")) {
                triggerCrossFade = true;
                ctrl.posePreset = render::CharacterPosePreset::RelaxedStudio;
                ctrlChanged = true;
            }
        }

        if (discoveredAnimationClips_.empty()) {
            ImGui::TextWrapped("No .mcanim.bin clips found. Run: python Tools/ConvertSkyrimHkxAnimation.py --batch-curated");
        } else {
            const float availX = ImGui::GetContentRegionAvail().x;
            float lineX = 0.0f;
            for (size_t i = 0u; i < discoveredAnimationClips_.size(); ++i) {
                const auto& clip = discoveredAnimationClips_[i];
                const bool active = (ctrl.posePreset == render::CharacterPosePreset::AnimationClip) &&
                    st.hasLoadedClip && (st.loadedClipName == clip.name);
                const float btnW = ImGui::CalcTextSize(clip.label.c_str()).x + ImGui::GetStyle().FramePadding.x * 2.0f;
                if (i > 0u && lineX + btnW + ImGui::GetStyle().ItemSpacing.x <= availX) {
                    ImGui::SameLine();
                } else {
                    lineX = 0.0f;
                }
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.52f, 0.78f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.62f, 0.90f, 1.0f));
                }
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Button(clip.label.c_str())) {
                    std::string clipErr;
                    auto loadRes = rig->loadAnimationClip(clip.filePath, /*switchToClipMode=*/true, /*crossFade=*/true, &clipErr);
                    if (loadRes) {
                        ctrl = rig->controls();
                        animationClipStatus_ = "Playing '" + clip.label + "'";
                        viewportPreviewNeedsRender_ = true;
                    } else {
                        animationClipStatus_ = "Load failed: " + (clipErr.empty() ? std::string(render::errorToString(loadRes.error())) : clipErr);
                    }
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("[%s] %.2fs @ %.1fHz (%u frames)\n%s",
                        clip.category.c_str(),
                        clip.durationSeconds,
                        clip.sampleRateHz,
                        clip.frameCount,
                        clip.filePath.filename().string().c_str());
                }
                ImGui::PopID();
                if (active) {
                    ImGui::PopStyleColor(2);
                }
                lineX += btnW + ImGui::GetStyle().ItemSpacing.x;
            }
        }

        if (st.hasLoadedClip) {
            ImGui::Separator();
            if (ctrl.clipPlaying) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.56f, 0.36f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.25f, 0.66f, 0.42f, 1.0f));
            }
            if (ImGui::Button(ctrl.clipPlaying ? "Pause##HkxClip" : "Play##HkxClip")) {
                ctrl.clipPlaying = !ctrl.clipPlaying;
                if (ctrl.clipPlaying && ctrl.posePreset != render::CharacterPosePreset::AnimationClip) {
                    triggerCrossFade = true;
                    ctrl.posePreset = render::CharacterPosePreset::AnimationClip;
                }
                ctrlChanged = true;
            }
            if (ctrl.clipPlaying) {
                ImGui::PopStyleColor(2);
            }
            ImGui::SameLine();
            if (ImGui::Button("Restart##HkxClip")) {
                rig->setClipTimeSeconds(0.0f);
                viewportPreviewNeedsRender_ = true;
            }
            ImGui::SameLine();
            ctrlChanged |= ImGui::Checkbox("Loop##HkxClip", &ctrl.clipLoop);

            float scrubTime = rig->clipTimeSeconds();
            const float clipDur = std::max(rig->clipDurationSeconds(), 1e-4f);
            if (ImGui::SliderFloat("Timeline##HkxClip", &scrubTime, 0.0f, clipDur, "%.2f s")) {
                rig->setClipTimeSeconds(scrubTime);
                if (ctrl.posePreset != render::CharacterPosePreset::AnimationClip) {
                    ctrl.posePreset = render::CharacterPosePreset::AnimationClip;
                    ctrlChanged = true;
                }
                viewportPreviewNeedsRender_ = true;
            }
            ctrlChanged |= ImGui::SliderFloat("Playback Speed##HkxClip", &ctrl.clipPlaybackSpeed, 0.10f, 2.50f, "%.2fx");
            ctrlChanged |= ImGui::SliderFloat("Cross-Fade##HkxClip", &ctrl.clipCrossFadeDurationSec, 0.0f, 1.20f, "%.2f s");
            ctrlChanged |= ImGui::Checkbox("Floor Contact Leg IK##HkxClip", &ctrl.clipFloorContactIk);
            ImGui::SameLine();
            ctrlChanged |= ImGui::Checkbox("Additive Breathing##HkxClip", &ctrl.clipAdditiveBreathing);
        }
        if (!animationClipStatus_.empty()) {
            ImGui::TextDisabled("%s", animationClipStatus_.c_str());
        }
    }
    ImGui::EndDisabled();

    ImGui::BeginDisabled(!ctrl.enabled);
    if (ImGui::CollapsingHeader("High-Heel Posture", ImGuiTreeNodeFlags_DefaultOpen)) {
        static constexpr const char* kHeelModes[] = {
            "Auto (Manifest)",
            "Flat",
            "Pre-Posed Baked",
            "Procedural Ankle Pose",
        };
        int hhIdx = static_cast<int>(ctrl.highHeelMode);
        if (ImGui::Combo("Heel Mode", &hhIdx, kHeelModes, static_cast<int>(std::size(kHeelModes)))) {
            ctrl.highHeelMode = static_cast<render::HighHeelPostureMode>(hhIdx);
            if (ctrl.highHeelMode == render::HighHeelPostureMode::ProceduralAnklePose &&
                ctrl.proceduralHeelHeightMeters < 0.005f) {
                ctrl.proceduralHeelHeightMeters = 0.085f;
            }
            ctrlChanged = true;
        }
        const bool procHeelActive = (ctrl.highHeelMode == render::HighHeelPostureMode::ProceduralAnklePose);
        ImGui::BeginDisabled(!procHeelActive);
        float heelCm = ctrl.proceduralHeelHeightMeters * 100.0f;
        if (ImGui::SliderFloat("Procedural Heel (cm)", &heelCm, 0.0f, 11.5f, "%.1f cm")) {
            ctrl.proceduralHeelHeightMeters = std::clamp(heelCm * 0.01f, 0.0f, 0.115f);
            ctrlChanged = true;
        }
        ImGui::EndDisabled();
        ImGui::TextDisabled("Manifest: %s (+%.2f cm) | Live Proc Lift: +%.2f cm",
            st.manifestHighHeelMode == render::HighHeelPostureMode::PrePosedBaked ? "PrePosedBaked" : "Flat",
            st.manifestHighHeelLiftMeters * 100.0f,
            st.effectiveProceduralLiftMeters * 100.0f);
    }

    if (ImGui::CollapsingHeader("Live Idle & Breathing", ImGuiTreeNodeFlags_DefaultOpen)) {
        ctrlChanged |= ImGui::Checkbox("Thoracic & Belly Breathing", &ctrl.breathingEnabled);
        ImGui::BeginDisabled(!ctrl.breathingEnabled);
        ctrlChanged |= ImGui::SliderFloat("Breath Rate", &ctrl.breathingRateHz, 0.05f, 1.0f, "%.2f Hz");
        ctrlChanged |= ImGui::SliderFloat("Breath Amplitude", &ctrl.breathingAmplitude, 0.0f, 2.0f, "%.2fx");
        ImGui::EndDisabled();

        const bool idleSupported = (ctrl.posePreset == render::CharacterPosePreset::RelaxedStudio ||
                                    ctrl.posePreset == render::CharacterPosePreset::Runway);
        ImGui::BeginDisabled(!idleSupported);
        ctrlChanged |= ImGui::Checkbox("Idle Micro-Motion (Sway & Gaze)", &ctrl.idleMicroMotionEnabled);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Gentle contrapposto weight-shift sway (with IK floor-pinned feet) and natural head/gaze drift.");
        }
        ImGui::BeginDisabled(!ctrl.idleMicroMotionEnabled);
        ctrlChanged |= ImGui::SliderFloat("Micro-Motion Scale", &ctrl.idleMicroMotionScale, 0.0f, 2.0f, "%.2fx");
        ImGui::EndDisabled();
        ImGui::EndDisabled();
    }

    // M3.1 Facial Vitality: Procedural Blink, Eye Look-At / Micro-Saccades & Facial Expressions
    if ((rig->hasFacialMorphs() || rig->hasEyeRig()) &&
        ImGui::CollapsingHeader("Facial Vitality & Expressions", ImGuiTreeNodeFlags_DefaultOpen)) {
        ctrlChanged |= ImGui::Checkbox("Enable Facial Vitality", &ctrl.facialAnimationEnabled);
        ImGui::BeginDisabled(!ctrl.facialAnimationEnabled);

        if (rig->hasFacialMorphs()) {
            ImGui::TextDisabled("Expression Presets:");
            bool presetApplied = false;
            if (ImGui::Button("Neutral"))      { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::Neutral);      presetApplied = true; }
            ImGui::SameLine();
            if (ImGui::Button("Soft Smile"))   { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::SoftSmile);    presetApplied = true; }
            ImGui::SameLine();
            if (ImGui::Button("Warm Smile"))   { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::WarmSmile);    presetApplied = true; }
            ImGui::SameLine();
            if (ImGui::Button("Surprised"))    { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::Surprised);    presetApplied = true; }
            if (ImGui::Button("Pensive"))      { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::Pensive);      presetApplied = true; }
            ImGui::SameLine();
            if (ImGui::Button("Fierce"))       { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::Fierce);       presetApplied = true; }
            ImGui::SameLine();
            if (ImGui::Button("Wink"))         { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::PlayfulWink);  presetApplied = true; }
            ImGui::SameLine();
            if (ImGui::Button("Closed"))       { rig->applyFacialExpressionPreset(render::CharacterFacialExpressionPreset::EyesClosed);   presetApplied = true; }
            if (presetApplied) {
                viewportPreviewNeedsRender_ = true;
            }

            ImGui::Separator();
            ctrlChanged |= ImGui::Checkbox("Auto Natural Blink", &ctrl.autoBlinkEnabled);
            ImGui::SameLine();
            if (ImGui::Button("Blink Now")) {
                rig->triggerBlinkNow();
                viewportPreviewNeedsRender_ = true;
            }
            ImGui::BeginDisabled(!ctrl.autoBlinkEnabled);
            ctrlChanged |= ImGui::SliderFloat("Blink Interval", &ctrl.blinkIntervalSeconds, 1.5f, 8.0f, "%.1f s");
            ImGui::EndDisabled();
            ctrlChanged |= ImGui::SliderFloat("Blink Closure Peak", &ctrl.blinkClosurePeak, 0.60f, 1.05f, "%.2f");
        }

        if (rig->hasEyeRig()) {
            ImGui::Separator();
            static constexpr const char* kEyeGazeLabels[] = {
                "Forward (Head-Aligned)",
                "Look At Camera",
                "Manual Yaw / Pitch",
            };
            int gazeIdx = static_cast<int>(ctrl.eyeGazeMode);
            if (ImGui::Combo("Eye Gaze Mode", &gazeIdx, kEyeGazeLabels, static_cast<int>(std::size(kEyeGazeLabels)))) {
                ctrl.eyeGazeMode = static_cast<render::CharacterEyeGazeMode>(gazeIdx);
                ctrlChanged = true;
            }
            if (ctrl.eyeGazeMode == render::CharacterEyeGazeMode::LookAtCamera) {
                ctrlChanged |= ImGui::Checkbox("RaceMenu Head+Neck Gaze Follow", &ctrl.headGazeFollowEnabled);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "Coordinated Spine2 + Neck + Head + Dual-Eye camera tracking with smooth deadzone,\n"
                        "editorial head roll, exponential damping, and graceful behind-character release.");
                }
                if (ctrl.headGazeFollowEnabled) {
                    ctrlChanged |= ImGui::SliderFloat("Head Gaze Weight", &ctrl.headGazeFollowWeight, 0.0f, 1.2f, "%.2f");
                    ctrlChanged |= ImGui::SliderFloat("Head Max Yaw", &ctrl.headGazeMaxYawDeg, 0.0f, 55.0f, "%.0f deg");
                    ctrlChanged |= ImGui::SliderFloat("Head Max Pitch", &ctrl.headGazeMaxPitchDeg, 0.0f, 35.0f, "%.0f deg");
                    ctrlChanged |= ImGui::SliderFloat("Head Smooth Tau", &ctrl.headGazeSmoothingSec, 0.0f, 0.60f, "%.2f s");
                }
            }
            if (ctrl.eyeGazeMode == render::CharacterEyeGazeMode::Manual) {
                ctrlChanged |= ImGui::SliderFloat("Eye Yaw", &ctrl.eyeManualYawDeg, -16.0f, 16.0f, "%+.1f deg");
                ctrlChanged |= ImGui::SliderFloat("Eye Pitch", &ctrl.eyeManualPitchDeg, -11.0f, 11.0f, "%+.1f deg");
            }
            ctrlChanged |= ImGui::Checkbox("Eye Micro-Saccades", &ctrl.eyeMicroSaccadesEnabled);
            ImGui::BeginDisabled(!ctrl.eyeMicroSaccadesEnabled);
            ctrlChanged |= ImGui::SliderFloat("Saccade Amplitude", &ctrl.eyeSaccadeAmplitudeDeg, 0.0f, 5.0f, "%.1f deg");
            ImGui::EndDisabled();
            if (rig->hasFacialMorphs()) {
                ctrlChanged |= ImGui::SliderFloat("Eyelid Pitch Follow", &ctrl.eyelidGazeFollowStrength, 0.0f, 1.5f, "%.2fx");
                ctrlChanged |= ImGui::SliderFloat("Eyelid Yaw Coupling", &ctrl.eyelidYawCouplingStrength, 0.0f, 1.5f, "%.2fx");
                ctrlChanged |= ImGui::SliderFloat("Up-Gaze Brow Lift", &ctrl.gazeBrowLiftStrength, 0.0f, 1.5f, "%.2fx");
                ctrlChanged |= ImGui::Checkbox("Micro-Breath Lip Parting", &ctrl.breathLipPartingEnabled);
                if (ctrl.breathLipPartingEnabled) {
                    ImGui::BeginDisabled(!ctrl.breathingEnabled);
                    ctrlChanged |= ImGui::SliderFloat("Breath Lip Amplitude", &ctrl.breathLipPartingAmplitude, 0.0f, 2.0f, "%.2fx");
                    ImGui::EndDisabled();
                }
            }
            ImGui::TextDisabled(
                "Live Gaze: Head Y%+.1f P%+.1f R%+.1f | Eye Y%+.1f P%+.1f | LipBreath %.2f",
                st.liveHeadGazeYawDeg,
                st.liveHeadGazePitchDeg,
                st.liveHeadGazeRollDeg,
                st.liveEyeYawDeg,
                st.liveEyePitchDeg,
                st.liveBreathLipParting);
        }

        // M4.2 OpenRigLogic DNA Evaluator (GUI -> Raw -> PSD Correctives -> Joints / BlendShapes / Wrinkle Maps)
        if (rig->hasRigLogicDna()) {
            ImGui::Separator();
            ctrlChanged |= ImGui::Checkbox("OpenRigLogic DNA Evaluator (PSD + Joint)", &ctrl.rigLogicEnabled);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Toggle A/B between OpenRigLogic .dna evaluation (anti-clipping PSDs, BPCM eye joints, wrinkle maps)\n"
                    "and legacy direct linear morph blending.");
            }
            const auto& rlEval = rig->rigLogicEvaluator();
            const auto& rlSum = rlEval.summary();
            ImGui::TextDisabled("DNA '%s': %u GUI | %u Raw | %u PSD (%u corr) | %u Jnt | %u BS | %.2f us",
                rlSum.dnaName.c_str(),
                rlSum.guiControlCount,
                rlSum.rawControlCount,
                rlSum.psdCount,
                rlSum.psdCorrectiveRuleCount,
                rlSum.jointCount,
                rlSum.blendShapeChannelCount,
                rlSum.lastEvalMicroseconds);

            ImGui::BeginDisabled(!ctrl.rigLogicEnabled);
            // M4.3 Dynamic Skin Wrinkles driven by OpenRigLogic 6-channel AnimatedMaps
            ctrlChanged |= ImGui::Checkbox("Dynamic Skin Wrinkles (Normal / Roughness / Cavity)", &ctrl.dynamicWrinklesEnabled);
            if (ctrl.dynamicWrinklesEnabled) {
                ctrlChanged |= ImGui::SliderFloat("Wrinkle Normal", &ctrl.dynamicWrinkleNormalStrength, 0.0f, 2.5f, "%.2fx");
                ctrlChanged |= ImGui::SliderFloat("Wrinkle Cavity AO", &ctrl.dynamicWrinkleCavityStrength, 0.0f, 2.5f, "%.2fx");
                ctrlChanged |= ImGui::SliderFloat("Wrinkle Roughness", &ctrl.dynamicWrinkleRoughnessStrength, 0.0f, 2.5f, "%.2fx");
                ctrlChanged |= ImGui::Checkbox("Debug Wrinkle/Periocular Mask", &ctrl.dynamicWrinkleDebugMask);
            }
            // M4.5A Corneal Snell Parallax Optics, Tear-Line Meniscus & Dynamic Cheek Blush
            ctrlChanged |= ImGui::Checkbox("Corneal Optics (Snell Parallax / Caustics / Lid Shadow)", &ctrl.eyeOpticsEnabled);
            if (ctrl.eyeOpticsEnabled) {
                ctrlChanged |= ImGui::SliderFloat("Eye Optics Strength", &ctrl.eyeOpticsStrength, 0.0f, 2.0f, "%.2fx");
            }
            ctrlChanged |= ImGui::Checkbox("Tear-Line Meniscus Wetness", &ctrl.tearLineWetnessEnabled);
            if (ctrl.tearLineWetnessEnabled) {
                ctrlChanged |= ImGui::SliderFloat("Tear-Line Gloss", &ctrl.tearLineWetnessStrength, 0.0f, 2.0f, "%.2fx");
            }
            ctrlChanged |= ImGui::Checkbox("Dynamic Emotional Cheek Blush", &ctrl.cheekBlushEnabled);
            if (ctrl.cheekBlushEnabled) {
                ctrlChanged |= ImGui::SliderFloat("Cheek Blush Scale", &ctrl.cheekBlushStrength, 0.0f, 2.0f, "%.2fx");
                ctrlChanged |= ImGui::SliderFloat("Cheek Blush Baseline", &ctrl.cheekBlushBase, 0.0f, 1.0f, "%.2f");
            }
            ImGui::TextDisabled("Live Periocular: LidShadow %.2f | CheekBlush %.2f", st.liveEyeLidShadow, st.liveCheekBlush);
            // M4.5C Parallel Procedural Facial Performance & Co-Articulated Soft-Speech Viseme Timeline
            ImGui::Separator();
            ImGui::TextDisabled("Facial Performance & Soft-Speech Visemes (M4.5C):");
            static constexpr const char* kFacialPerfLabels[] = {
                "Off (Static Preset / Manual)",
                "Runway Co-Performance (15.5s Synced)",
                "Soft Greeting & Whisper (9.6s Portrait)",
                "Emotional Acting Reel (12.0s Spectrum)",
            };
            int fpIdx = static_cast<int>(ctrl.facialPerformancePreset);
            if (ImGui::Combo("Acting Timeline##M45C", &fpIdx, kFacialPerfLabels, static_cast<int>(std::size(kFacialPerfLabels)))) {
                const auto newFp = static_cast<render::CharacterFacialPerformancePreset>(fpIdx);
                rig->setFacialPerformancePreset(newFp, /*resetTime=*/true);
                ctrl = rig->controls();
                viewportPreviewNeedsRender_ = true;
            }
            if (ctrl.facialPerformancePreset != render::CharacterFacialPerformancePreset::Off) {
                if (ctrl.facialPerformancePlaying) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.56f, 0.36f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.25f, 0.66f, 0.42f, 1.0f));
                }
                if (ImGui::Button(ctrl.facialPerformancePlaying ? "Pause##M45C" : "Play##M45C")) {
                    ctrl.facialPerformancePlaying = !ctrl.facialPerformancePlaying;
                    ctrlChanged = true;
                }
                if (ctrl.facialPerformancePlaying) {
                    ImGui::PopStyleColor(2);
                }
                ImGui::SameLine();
                if (ImGui::Button("Restart##M45C")) {
                    rig->setFacialPerformanceTimeSeconds(0.0f);
                    viewportPreviewNeedsRender_ = true;
                }
                ImGui::SameLine();
                ctrlChanged |= ImGui::Checkbox("Loop##M45C", &ctrl.facialPerformanceLoop);
                ImGui::SameLine();
                ctrlChanged |= ImGui::Checkbox("Sync Body Timeline##M45C", &ctrl.facialPerformanceSyncBodyTimeline);

                float fpTime = rig->facialPerformanceTimeSeconds();
                const float fpDur = std::max(rig->facialPerformanceDurationSeconds(), 0.1f);
                char fpFmt[128];
                std::snprintf(fpFmt, sizeof(fpFmt), "%.2fs / %.2fs [%s%s%s]",
                    fpTime, fpDur,
                    st.facialPerformanceCueLabel.c_str(),
                    st.facialPerformanceActiveViseme.empty() ? "" : " | ",
                    st.facialPerformanceActiveViseme.c_str());
                if (ImGui::SliderFloat("Acting Scrub##M45C", &fpTime, 0.0f, fpDur, fpFmt)) {
                    rig->setFacialPerformanceTimeSeconds(fpTime);
                    if (ctrl.facialPerformanceSyncBodyTimeline &&
                        ctrl.posePreset == render::CharacterPosePreset::AnimationStateMachine &&
                        ctrl.animTimelinePreset != render::CharacterAnimTimelinePreset::Off) {
                        rig->setAnimTimelineTimeSeconds(fpTime);
                    }
                    viewportPreviewNeedsRender_ = true;
                }
                // Clickable emotional beat cue chips
                const auto& cues = rig->facialPerformanceCues();
                const float fpAvail = ImGui::GetContentRegionAvail().x;
                float cStart = 0.0f;
                float cx = 0.0f;
                for (size_t ci = 0u; ci < cues.size(); ++ci) {
                    const float cw = ImGui::CalcTextSize(cues[ci].label.c_str()).x + ImGui::GetStyle().FramePadding.x * 2.0f;
                    if (ci > 0u && cx + cw + ImGui::GetStyle().ItemSpacing.x <= fpAvail) {
                        ImGui::SameLine();
                    } else {
                        cx = 0.0f;
                    }
                    const bool isCurCue = (ci == st.facialPerformanceCueIndex);
                    if (isCurCue) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.58f, 0.28f, 0.50f, 1.0f));
                    }
                    ImGui::PushID(static_cast<int>(ci) + 4900);
                    if (ImGui::SmallButton(cues[ci].label.c_str())) {
                        const float jumpT = cStart + std::min(cues[ci].durationSec * 0.45f, 0.70f);
                        rig->setFacialPerformanceTimeSeconds(jumpT);
                        if (ctrl.facialPerformanceSyncBodyTimeline &&
                            ctrl.posePreset == render::CharacterPosePreset::AnimationStateMachine &&
                            ctrl.animTimelinePreset != render::CharacterAnimTimelinePreset::Off) {
                            rig->setAnimTimelineTimeSeconds(jumpT);
                        }
                        viewportPreviewNeedsRender_ = true;
                    }
                    ImGui::PopID();
                    if (isCurCue) {
                        ImGui::PopStyleColor(1);
                    }
                    cx += cw + ImGui::GetStyle().ItemSpacing.x;
                    cStart += std::max(cues[ci].durationSec, 0.05f);
                }

                char spBuf[64];
                std::snprintf(spBuf, sizeof(spBuf), "Soft Speech Viseme: %s (%.0f%%)",
                    st.facialPerformanceActiveViseme.empty() ? "quiet" : st.facialPerformanceActiveViseme.c_str(),
                    st.facialPerformanceSpeechEnvelope * 100.0f);
                ImGui::ProgressBar(st.facialPerformanceSpeechEnvelope, ImVec2(-1.0f, 0.0f), spBuf);

                ctrlChanged |= ImGui::Checkbox("11-Viseme Soft Speech##M45C", &ctrl.facialPerformanceSpeechEnabled);
                ImGui::SameLine();
                ctrlChanged |= ImGui::Checkbox("Head/Gaze Accents##M45C", &ctrl.facialPerformanceHeadGazeAccents);
                ctrlChanged |= ImGui::SliderFloat("Emotion Intensity##M45C", &ctrl.facialPerformanceIntensity, 0.0f, 1.50f, "%.2fx");
                ctrlChanged |= ImGui::SliderFloat("Speech Amplitude##M45C", &ctrl.facialPerformanceSpeechIntensity, 0.0f, 1.50f, "%.2fx");
                ctrlChanged |= ImGui::SliderFloat("Acting Speed##M45C", &ctrl.facialPerformanceSpeed, 0.25f, 2.00f, "%.2fx");
            }
            if (ImGui::TreeNode("DNA GUI Controls")) {
                bool guiChanged = false;
                if (ImGui::Button("Reset DNA GUI (0)")) {
                    rig->resetRigLogicGuiControls();
                    guiChanged = true;
                }
                const auto& guiNames = rlEval.guiControlNames();
                const auto guiVals = rig->rigLogicGuiControlValues();
                const size_t guiCount = std::min(guiNames.size(), guiVals.size());
                for (size_t gi = 0u; gi < guiCount; ++gi) {
                    const std::string& gName = guiNames[gi];
                    const bool bidirectional =
                        (gName == "CTRL_eyeGazeYaw" || gName == "CTRL_eyeGazePitch");
                    float val = guiVals[gi];
                    ImGui::PushID(static_cast<int>(gi));
                    if (ImGui::SliderFloat(gName.c_str(), &val, bidirectional ? -1.0f : 0.0f, 1.0f, "%.2f")) {
                        if (rig->setRigLogicGuiControl(static_cast<uint16_t>(gi), val)) {
                            guiChanged = true;
                        }
                    }
                    if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                        if (rig->setRigLogicGuiControl(static_cast<uint16_t>(gi), 0.0f)) {
                            guiChanged = true;
                        }
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Right-click to reset '%s' to 0.00", gName.c_str());
                    }
                    ImGui::PopID();
                }
                if (guiChanged) {
                    viewportPreviewNeedsRender_ = true;
                }
                ImGui::TreePop();
            }

            const auto& animMaps = rlEval.animatedMaps();
            if (!animMaps.empty() && ImGui::TreeNode("DNA AnimatedMaps & Active PSDs")) {
                ImGui::TextDisabled("Dynamic Wrinkle Map Weights:");
                for (const auto& am : animMaps) {
                    char overlay[32];
                    std::snprintf(overlay, sizeof(overlay), "%.2f", am.value);
                    ImGui::ProgressBar(std::clamp(am.value, 0.0f, 1.0f), ImVec2(140.0f, 0.0f), overlay);
                    ImGui::SameLine();
                    ImGui::TextUnformatted(am.name.c_str());
                }
                const auto psdVals = rlEval.evaluatedPsdValues();
                uint32_t activePsdShown = 0u;
                const auto& bsBindings = rlEval.blendShapeBindings();
                for (size_t i = 0u; i < bsBindings.size(); ++i) {
                    if (!bsBindings[i].name.starts_with("PSD_")) {
                        continue;
                    }
                    const auto bsWeights = rlEval.evaluatedBlendShapeWeights();
                    if (i < bsWeights.size() && bsWeights[i] > 0.005f) {
                        if (activePsdShown == 0u) {
                            ImGui::Separator();
                            ImGui::TextDisabled("Active Anti-Clipping PSDs:");
                        }
                        ImGui::TextDisabled("  %s = %.3f", bsBindings[i].name.c_str(), bsWeights[i]);
                        ++activePsdShown;
                    }
                }
                if (activePsdShown == 0u && !psdVals.empty()) {
                    ImGui::TextDisabled("Active PSDs: none (neutral/non-conflicting pose)");
                }
                ImGui::TreePop();
            }
            ImGui::EndDisabled();
        }

        // Direct Face Morph Sliders (subset of morphSliders_ with group == "Face")
        if (rig->hasFacialMorphs() && ImGui::TreeNode("Face Expression Sliders")) {
            bool faceMorphChanged = false;
            if (ImGui::Button("Reset Face (0)")) {
                rig->resetFacialMorphWeights();
                faceMorphChanged = true;
            }
            const auto& allSliders = rig->morphSliders();
            const auto weights = rig->morphWeights();
            for (const auto& s : allSliders) {
                if (s.group != "Face") { continue; }
                float val = (s.index < weights.size()) ? weights[s.index] : 0.0f;
                ImGui::PushID(static_cast<int>(s.index));
                if (ImGui::SliderFloat(s.name.c_str(), &val, s.minValue, s.maxValue, "%.2f")) {
                    if (rig->setMorphWeight(s.index, val)) {
                        faceMorphChanged = true;
                    }
                }
                if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                    if (rig->setMorphWeight(s.index, 0.0f)) {
                        faceMorphChanged = true;
                    }
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Right-click to reset '%s' to 0.00", s.name.c_str());
                }
                ImGui::PopID();
            }
            if (faceMorphChanged) {
                viewportPreviewNeedsRender_ = true;
            }
            ImGui::TreePop();
        }
        ImGui::EndDisabled();
    }

    // M2.4 CBBE 3BA Controlled Damped Soft-Body Physics (Breasts / Glutes / Belly)
    if (ImGui::CollapsingHeader("3BA Soft-Body Physics", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (!rig->hasSoftBodyBones()) {
            ImGui::TextDisabled("No active 3BA breast/glute/belly bones in this rig.");
        } else {
            ctrlChanged |= ImGui::Checkbox("Enable 3BA Soft-Body", &ctrl.softBodyEnabled);
            ImGui::BeginDisabled(!ctrl.softBodyEnabled);
            if (ImGui::Button("Subtle")) {
                ctrl.softBodyAmplitude = 0.55f;
                ctrl.softBodyStiffness = 1.35f;
                ctrl.softBodyDamping = 1.25f;
                ctrlChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Natural")) {
                ctrl.softBodyAmplitude = 1.00f;
                ctrl.softBodyStiffness = 1.00f;
                ctrl.softBodyDamping = 1.00f;
                ctrlChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Dynamic")) {
                ctrl.softBodyAmplitude = 1.45f;
                ctrl.softBodyStiffness = 0.78f;
                ctrl.softBodyDamping = 0.75f;
                ctrlChanged = true;
            }
            ctrlChanged |= ImGui::SliderFloat("Soft-Body Amplitude", &ctrl.softBodyAmplitude, 0.0f, 2.0f, "%.2fx");
            ctrlChanged |= ImGui::SliderFloat("Soft-Body Stiffness", &ctrl.softBodyStiffness, 0.35f, 2.50f, "%.2fx");
            ctrlChanged |= ImGui::SliderFloat("Soft-Body Damping", &ctrl.softBodyDamping, 0.35f, 2.00f, "%.2fx");
            ImGui::EndDisabled();
        }
    }

    // M2.3 Custom Outfit SMP Secondary Dynamics, Body Collision & Wind Controls
    if (ImGui::CollapsingHeader("SMP Cloth & Wind Physics", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (!rig->hasSmpPhysicsBodies()) {
            ImGui::TextDisabled("No custom SMP cloth/vine bones in this rig.");
        } else {
            ctrlChanged |= ImGui::Checkbox("Enable SMP Physics", &ctrl.smpPhysicsEnabled);
            ImGui::SameLine();
            if (ImGui::Button("Reset Physics")) {
                rig->resetSmpSimulation();
                viewportPreviewNeedsRender_ = true;
            }

            ImGui::BeginDisabled(!ctrl.smpPhysicsEnabled);
            ctrlChanged |= ImGui::Checkbox("Body Collision (Morph-Coupled)", &ctrl.smpBodyCollisionEnabled);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Prevents skirts & loincloths from penetrating pelvis, glutes, thighs, and calves (auto-expands with morph sliders).");
            }
            if (st.smpLeafBoneCount > 0u) {
                ctrlChanged |= ImGui::Checkbox("Vine & Collar Leaf Flutter", &ctrl.smpLeafFlutterEnabled);
            }

            // Quick Wind Presets
            if (ImGui::Button("Calm")) {
                ctrl.smpWindStrength = 0.0f;
                ctrl.smpWindTurbulence = 0.20f;
                ctrlChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Studio")) {
                ctrl.smpWindStrength = 0.65f;
                ctrl.smpWindTurbulence = 0.45f;
                ctrlChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Breeze")) {
                ctrl.smpWindStrength = 2.4f;
                ctrl.smpWindTurbulence = 0.55f;
                ctrlChanged = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Gust")) {
                ctrl.smpWindStrength = 4.5f;
                ctrl.smpWindTurbulence = 0.75f;
                ctrlChanged = true;
            }
            if (auto* simNode = renderGraph_.findNode("SimGuides")) {
                ImGui::SameLine();
                if (ImGui::Button("Sync Hair Wind")) {
                    const float az = ctrl.smpWindAzimuthDeg * (3.14159265f / 180.0f);
                    const float gWind = std::clamp(ctrl.smpWindStrength * 0.40f, 0.0f, 4.0f);
                    (void)renderGraph_.setNodeRuntimeProperty(
                        simNode->id,
                        "wind",
                        nlohmann::json::array({std::cos(az) * gWind, 0.0f, std::sin(az) * gWind}));
                    (void)renderGraph_.setNodeRuntimeProperty(
                        simNode->id,
                        "windTurbulence",
                        std::clamp(ctrl.smpWindTurbulence * 0.45f, 0.0f, 1.5f));
                    viewportPreviewNeedsRender_ = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Apply the current SMP wind vector & turbulence to Groom SimGuides hair physics.");
                }
            }

            ctrlChanged |= ImGui::SliderFloat("Wind Strength", &ctrl.smpWindStrength, 0.0f, 8.0f, "%.2f m/s");
            ctrlChanged |= ImGui::SliderFloat("Wind Azimuth", &ctrl.smpWindAzimuthDeg, -180.0f, 180.0f, "%.0f deg");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Horizontal wind direction: 0=+X (Char Left), 90=+Z (Front), -90=-Z (Back).");
            }
            ctrlChanged |= ImGui::SliderFloat("Wind Turbulence", &ctrl.smpWindTurbulence, 0.0f, 1.5f, "%.2f");
            ctrlChanged |= ImGui::SliderFloat("Cloth Stiffness", &ctrl.smpStiffness, 0.10f, 2.50f, "%.2fx");
            ctrlChanged |= ImGui::SliderFloat("Damping", &ctrl.smpDamping, 0.5f, 12.0f, "%.1f");
            ctrlChanged |= ImGui::SliderFloat("Gravity Scale", &ctrl.smpGravityScale, 0.0f, 2.0f, "%.2fx");
            ImGui::EndDisabled();
        }
    }

    if (ctrlChanged || (ctrl.enabled && rig->wantsContinuousAnimation(&scene_))) {
        if (ctrlChanged) {
            if (triggerCrossFade) {
                rig->triggerPoseCrossFade();
            }
            rig->setControls(ctrl);
        }
        viewportPreviewNeedsRender_ = true;
    }

    // M2.2 GPU Real-Time Body & Outfit Lock-Step Morph Sliders (excluding "Face" sliders shown above)
    const auto& sliders = rig->morphSliders();
    const bool hasBodySliders = std::any_of(sliders.begin(), sliders.end(),
        [](const render::CharacterMorphSliderDesc& s) { return s.group != "Face"; });
    if (hasBodySliders && ImGui::CollapsingHeader("Body & Outfit Morphs (GPU Lock-Step)", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool morphChanged = false;
        if (ImGui::Button("Reset Body (0)")) {
            rig->resetBodyMorphWeights();
            morphChanged = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Curvier")) {
            static constexpr std::pair<std::string_view, float> kCurvier[] = {
                {"Breasts", 0.55f}, {"BreastCleavage", 0.35f}, {"Waist", -0.35f},
                {"Hips", 0.45f}, {"BigButt", 0.55f}, {"Thighs", 0.30f},
            };
            rig->applyMorphPreset(kCurvier);
            morphChanged = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Voluptuous")) {
            static constexpr std::pair<std::string_view, float> kVoluptuous[] = {
                {"Breasts", 0.95f}, {"BreastsNewSH", 0.45f}, {"BreastCleavage", 0.55f},
                {"Waist", -0.50f}, {"Hips", 0.70f}, {"BigButt", 0.85f}, {"Thighs", 0.50f},
            };
            rig->applyMorphPreset(kVoluptuous);
            morphChanged = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Athletic")) {
            static constexpr std::pair<std::string_view, float> kAthletic[] = {
                {"BreastsSmall", 0.45f}, {"Waist", -0.25f}, {"SlimThighs", 0.45f},
                {"ShoulderWidth", 0.25f}, {"TummyTuck", 0.35f}, {"ButtSmall", 0.25f},
            };
            rig->applyMorphPreset(kAthletic);
            morphChanged = true;
        }

        ImGui::SetNextItemWidth(-1.0f);
        ImGui::InputTextWithHint("##MorphFilter", "Filter sliders...", characterMorphFilter_, sizeof(characterMorphFilter_));

        auto matchesFilter = [&](const std::string& text) -> bool {
            if (characterMorphFilter_[0] == '\0') { return true; }
            std::string hay = text;
            std::string needle = characterMorphFilter_;
            std::transform(hay.begin(), hay.end(), hay.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            std::transform(needle.begin(), needle.end(), needle.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            return hay.find(needle) != std::string::npos;
        };

        // Collect unique body/outfit groups in display order (exclude "Face" which has its own Facial Vitality section)
        std::vector<std::string> groups;
        for (const auto& s : sliders) {
            if (s.group == "Face") { continue; }
            if (std::find(groups.begin(), groups.end(), s.group) == groups.end()) {
                groups.push_back(s.group);
            }
        }

        const auto weights = rig->morphWeights();
        for (const std::string& grp : groups) {
            bool anyVisible = false;
            for (const auto& s : sliders) {
                if (s.group == grp && matchesFilter(s.name)) {
                    anyVisible = true;
                    break;
                }
            }
            if (!anyVisible) { continue; }

            const ImGuiTreeNodeFlags flags = (characterMorphFilter_[0] != '\0' || grp == "Chest" || grp == "Torso" || grp == "Hips")
                ? ImGuiTreeNodeFlags_DefaultOpen
                : ImGuiTreeNodeFlags_None;
            if (ImGui::TreeNodeEx(grp.c_str(), flags)) {
                for (const auto& s : sliders) {
                    if (s.group != grp || !matchesFilter(s.name)) { continue; }
                    float val = (s.index < weights.size()) ? weights[s.index] : 0.0f;
                    ImGui::PushID(static_cast<int>(s.index));
                    if (ImGui::SliderFloat(s.name.c_str(), &val, s.minValue, s.maxValue, "%+.2f")) {
                        if (rig->setMorphWeight(s.index, val)) {
                            morphChanged = true;
                        }
                    }
                    if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                        if (rig->setMorphWeight(s.index, 0.0f)) {
                            morphChanged = true;
                        }
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Right-click to reset '%s' to 0.00 (baked baseline)", s.name.c_str());
                    }
                    ImGui::PopID();
                }
                ImGui::TreePop();
            }
        }

        if (morphChanged) {
            viewportPreviewNeedsRender_ = true;
        }
    }
    ImGui::EndDisabled();

    ImGui::End();
}

void EditorApplication::drawScenePanel()
{
    ImGui::Begin("Scene Browser");

    ImGui::TextUnformatted(scene_.sources().size() > 1u ? "Composite Scene" : "3D Scene");
    if (scene_.valid()) {
        ImGui::TextWrapped("Path: %s", scene_.sourcePath().string().c_str());
        ImGui::Text("Document: %s%s", scene_.documentPath().string().c_str(), scene_.dirty() ? " *" : "");
    } else {
        ImGui::TextDisabled("No scene loaded.");
    }

    if (ImGui::Button("Clear")) {
        requestPendingSceneAction(PendingSceneAction::Clear);
    }
    if (pendingSceneLoad_.valid() || pendingSceneResourcePreparation_) {
        const scene::SceneLoadProgress progress = pendingSceneResourcePreparation_
            ? pendingSceneResourceProgress_
            : pendingSceneLoad_.progress();
        const double elapsedSeconds = std::chrono::duration<double>(progress.elapsed).count();
        ImGui::Separator();
        ImGui::Text(
            "Loading: %s (%.1fs)",
            scene::sceneLoadPhaseName(progress.phase),
            elapsedSeconds);
        ImGui::ProgressBar(progress.fraction, ImVec2(-1.0f, 0.0f));
        if (!progress.currentItem.empty()) {
            ImGui::TextWrapped("%s", progress.currentItem.c_str());
        }
        if (progress.status == scene::SceneLoadStatus::Running && ImGui::Button("Cancel Load")) {
            cancelSceneLoad();
            sceneStatus_ = "Scene load cancellation requested.";
        }
    }

    if (!sceneStatus_.empty()) {
        ImGui::TextWrapped("%s", sceneStatus_.c_str());
    }
    ImGui::TextDisabled("Ray tracing uses streamed CLAS, maintained automatically.");
    const scene::LoadResult& loadResult = scene_.lastLoadResult();
    if (!loadResult.warning.empty()) {
        ImGui::TextWrapped("Warning: %s", loadResult.warning.c_str());
    }
    if (!loadResult.error.empty() && !loadResult.success) {
        ImGui::TextWrapped("Error: %s", loadResult.error.c_str());
    }

    ImGui::Separator();
    drawCameraControls();

    if (!scene_.valid()) {
        ImGui::Separator();
        ImGui::TextDisabled(
            "Load a glTF, USD, or .metallic_scene.json file to inspect its scene graph.");
        ImGui::End();
        return;
    }

    ImGui::Separator();
    if (scene_.sources().size() > 1u &&
        ImGui::CollapsingHeader(
            ("Sources (" + std::to_string(scene_.sources().size()) + ")").c_str(),
            ImGuiTreeNodeFlags_DefaultOpen)) {
        for (size_t sourceIndex = 0; sourceIndex < scene_.sources().size(); ++sourceIndex) {
            const scene::SceneSourceDesc& source = scene_.sources()[sourceIndex];
            ImGui::PushID(static_cast<int>(sourceIndex));
            bool enabled = source.enabled;
            if (ImGui::Checkbox("##SourceEnabled", &enabled) &&
                scene_.setSourceEnabled(source.id, enabled)) {
                sceneNonTransformDirty_ = true;
                updateSceneDirtyState();
                notifyScenePropertiesChanged();
                sceneStatus_ = enabled
                    ? "Enabled scene source: " + source.id
                    : "Disabled scene source: " + source.id;
            }
            ImGui::SameLine();
            ImGui::TextUnformatted(source.id.c_str());
            ImGui::Indent();
            ImGui::TextWrapped("%s", source.path.string().c_str());
            ImGui::TextDisabled(
                "Mount translation: %.3f, %.3f, %.3f",
                source.mountMatrix.a03,
                source.mountMatrix.a13,
                source.mountMatrix.a23);
            ImGui::Unindent();
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Asset Info")) {
        const scene::SceneAssetInfo& asset = scene_.assetInfo();
        ImGui::Text("Path: %s", scene_.sourcePath().string().c_str());
        ImGui::Text("Format Version: %s", asset.version.empty() ? "-" : asset.version.c_str());
        if (!asset.generator.empty()) {
            ImGui::TextWrapped("Generator: %s", asset.generator.c_str());
        }
        if (!asset.copyright.empty()) {
            ImGui::TextWrapped("Copyright: %s", asset.copyright.c_str());
        }
        if (!asset.minVersion.empty()) {
            ImGui::Text("Min Version: %s", asset.minVersion.c_str());
        }
    }

    if (ImGui::BeginTabBar("SceneBrowserTabs")) {
        if (ImGui::BeginTabItem("Scene Graph")) {
            drawSceneGraphTab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Scene List")) {
            drawSceneListTab();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    ImGui::End();
}

void EditorApplication::drawSceneGraphTab()
{
    if (!scene_.valid()) {
        ImGui::TextDisabled("No scene loaded.");
        return;
    }

    constexpr ImGuiTableFlags tableFlags =
        ImGuiTableFlags_RowBg |
        ImGuiTableFlags_BordersOuter |
        ImGuiTableFlags_BordersV |
        ImGuiTableFlags_ScrollY |
        ImGuiTableFlags_Resizable;
    if (!ImGui::BeginTable("SceneGraphTable", 2, tableFlags, ImVec2(0.0f, 360.0f * mainScale_))) {
        return;
    }

    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Tags", ImGuiTableColumnFlags_WidthFixed, 112.0f * mainScale_);
    ImGui::TableHeadersRow();

    const auto& graph = scene_.sceneGraph();
    SceneGraphAttachmentMap attachments;
    for (const auto& decal : scene_.decals()) {
        attachments[scene_.decalSceneGraphParent(decal.id)].decals.push_back(&decal);
    }
    for (const auto& fur : scene_.shellFurInstances()) {
        scene::SceneEntity parentEntity = scene::kNullSceneEntity;
        if (fur.attachedRenderNode >= 0 &&
            static_cast<size_t>(fur.attachedRenderNode) < scene_.renderNodes().size()) {
            const int32_t nodeIdx = scene_.renderNodes()[static_cast<size_t>(fur.attachedRenderNode)].nodeIndex;
            if (nodeIdx >= 0) {
                parentEntity = scene_.objectForNode(nodeIdx).entity();
            }
        }
        attachments[parentEntity].shellFurs.push_back(&fur);
    }
    const auto addWorldItem = [&](scene::WorldItemType type, uint64_t id) {
        const scene::WorldItemId item{type, id};
        attachments[scene_.worldItemSceneGraphParent(item)].worldItems.push_back(item);
    };
    for (const auto& volume : scene_.worldEnvironment().volumetricFog.localVolumes) {
        addWorldItem(scene::WorldItemType::LocalFogVolume, volume.stableId);
    }
    const auto& lighting = scene_.lighting();
    for (const auto& light : lighting.lights) {
        if (!light.imported) { addWorldItem(scene::WorldItemType::PunctualLight, light.stableId); }
    }
    for (const auto& light : lighting.rectLights) { addWorldItem(scene::WorldItemType::RectLight, light.stableId); }
    const auto* decal = selectedDecal();
    const auto* shellFur = selectedShellFur();
    const auto worldItem = selectedWorldItem();
    scene::ConstSceneObject selected{};
    if (decal) {
        selected = graph.object(scene_.decalSceneGraphParent(decal->id));
    } else if (shellFur) {
        if (shellFur->attachedRenderNode >= 0 &&
            static_cast<size_t>(shellFur->attachedRenderNode) < scene_.renderNodes().size()) {
            const int32_t nodeIdx = scene_.renderNodes()[static_cast<size_t>(shellFur->attachedRenderNode)].nodeIndex;
            if (nodeIdx >= 0) {
                selected = scene_.objectForNode(nodeIdx);
            }
        }
    } else if (worldItem) {
        selected = graph.object(scene_.worldItemSceneGraphParent(*worldItem));
    } else {
        selected = selectedSceneObject();
    }
    const bool revealSelection = selected && (sceneTreeSelection_ != selected.entity() ||
        sceneTreeSelectionLifetime_ != graph.lifetimeRevision());
    sceneTreeSelection_ = selected.entity();
    sceneTreeSelectionLifetime_ = graph.lifetimeRevision();
    std::vector<scene::SceneEntity> revealPath;
    if (revealSelection) {
        if (decal || shellFur || worldItem || selectedRenderNode()) { revealPath.push_back(selected.entity()); }
        for (auto parent = selected.getComponent<scene::RelationshipComponent>().parent;
            parent != scene::kNullSceneEntity; parent = graph.object(parent).getComponent<scene::RelationshipComponent>().parent) {
            revealPath.push_back(parent);
        }
    }

    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const std::string sceneLabel = scene_.sources().size() > 1u
        ? scene_.sceneName()
        : "Scene-" + std::to_string(scene_.sceneIndex()) + " " + scene_.sceneName();
    if (revealSelection) { ImGui::SetNextItemOpen(true); }
    const bool sceneOpen = ImGui::TreeNodeEx(
        "SceneRoot",
        ImGuiTreeNodeFlags_DefaultOpen |
            ImGuiTreeNodeFlags_OpenOnArrow |
            ImGuiTreeNodeFlags_SpanAvailWidth,
        "%s",
        sceneLabel.c_str());
    ImGui::TableNextColumn();
    if (scene_.isComposed()) {
        ImGui::Text("%zu sources", scene_.sources().size());
    } else {
        ImGui::Text("%zu roots", scene_.rootNodeIndices().size());
    }
    if (sceneOpen) {
        for (const scene::SceneEntity root : graph.roots()) {
            drawSceneNode(root, revealPath, attachments);
        }
        if (const auto ungrouped = attachments.find(scene::kNullSceneEntity); ungrouped != attachments.end()) {
            const auto drawGroup = [](const char* label, const auto& rows, const auto& draw) {
                if (rows.empty()) { return; }
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                const bool open = ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth);
                ImGui::TableNextColumn();
                ImGui::Text("%zu items", rows.size());
                if (open) {
                    for (const auto& row : rows) { draw(row); }
                    ImGui::TreePop();
                }
            };
            drawGroup("Decals", ungrouped->second.decals, [this](const auto* row) { drawSceneDecal(*row); });
            drawGroup("Shell Furs", ungrouped->second.shellFurs, [this](const auto* row) { drawSceneShellFur(*row); });
            drawGroup("Fog & Lights", ungrouped->second.worldItems, [this](auto row) { drawSceneWorldItem(row); });
        }
        ImGui::TreePop();
    }

    ImGui::EndTable();
}

void EditorApplication::drawSceneListSelectable(const char* label, int32_t index, int32_t type)
{
    const SceneSelectionType selectionType = static_cast<SceneSelectionType>(type);
    const bool selected = sceneSelection_.type == selectionType && sceneSelection_.index == index;
    if (ImGui::Selectable(label, selected)) {
        SceneSelection selection{
            .type = selectionType,
            .index = index,
        };
        if (selectionType == SceneSelectionType::Node) {
            selection.nodeIndex = index;
            selection.object = scene_.objectForNode(index).entity();
        } else if (selectionType == SceneSelectionType::Camera &&
            index >= 0 && static_cast<size_t>(index) < scene_.cameras().size()) {
            const scene::RenderCamera& camera = scene_.cameras()[static_cast<size_t>(index)];
            selection.nodeIndex = camera.nodeIndex;
            selection.object = camera.object;
        } else if (selectionType == SceneSelectionType::Light &&
            index >= 0 && static_cast<size_t>(index) < scene_.lights().size()) {
            const scene::RenderLight& light = scene_.lights()[static_cast<size_t>(index)];
            selection.nodeIndex = light.nodeIndex;
            selection.object = light.object;
        }
        if (scene_.sceneGraph().object(selection.object)) {
            selection.sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision();
        }
        sceneSelection_ = selection;
    }
}

void EditorApplication::drawSceneListTab()
{
    if (!scene_.valid()) {
        ImGui::TextDisabled("No scene loaded.");
        return;
    }

    if (ImGui::CollapsingHeader(("Nodes (" + std::to_string(scene_.nodes().size()) + ")").c_str())) {
        ImGui::BeginChild("NodesScrollRegion", ImVec2(0, 160.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.nodes().size(); ++index) {
            const scene::SceneNode& node = scene_.nodes()[index];
            const std::string label = "[" + std::to_string(index) + "] " + node.name;
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Node));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Meshes (" + std::to_string(scene_.meshes().size()) + ")").c_str())) {
        ImGui::BeginChild("MeshesScrollRegion", ImVec2(0, 140.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.meshes().size(); ++index) {
            const scene::SceneMesh& mesh = scene_.meshes()[index];
            const std::string label = "[" + std::to_string(index) + "] " + mesh.name +
                " (" + std::to_string(mesh.primitiveCount) + " primitives)";
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Mesh));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Render Primitives (" + std::to_string(scene_.renderPrimitives().size()) + ")").c_str())) {
        ImGui::BeginChild(
            "RenderPrimitivesScrollRegion",
            ImVec2(0, 180.0f * mainScale_),
            false,
            ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.renderPrimitives().size(); ++index) {
            const scene::RenderPrimitive& primitive = scene_.renderPrimitives()[index];
            const bool selected =
                sceneSelection_.type == SceneSelectionType::RenderPrimitive &&
                sceneSelection_.index == static_cast<int32_t>(index);
            const std::string label = "[" + std::to_string(index) + "] " + primitive.name +
                " / prim " + std::to_string(primitive.primitiveIndex) +
                " / mat " + std::to_string(primitive.materialIndex);
            if (ImGui::Selectable(label.c_str(), selected)) {
                sceneSelection_ = SceneSelection{
                    .type = SceneSelectionType::RenderPrimitive,
                    .index = static_cast<int32_t>(index),
                    .meshIndex = primitive.meshIndex,
                    .primitiveIndex = primitive.primitiveIndex,
                };
            }
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Materials (" + std::to_string(scene_.materials().size()) + ")").c_str())) {
        ImGui::BeginChild("MaterialsScrollRegion", ImVec2(0, 160.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.materials().size(); ++index) {
            const scene::RenderMaterial& material = scene_.materials()[index];
            const std::string label = "[" + std::to_string(index) + "] " + material.name;
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Material));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Cameras (" + std::to_string(scene_.cameras().size()) + ")").c_str())) {
        ImGui::BeginChild("CamerasScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.cameras().size(); ++index) {
            const scene::RenderCamera& camera = scene_.cameras()[index];
            const std::string label = "[" + std::to_string(index) + "] " + camera.name +
                " (" + scene::cameraTypeName(camera.type) + ")";
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Camera));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Lights (" + std::to_string(scene_.lights().size()) + ")").c_str())) {
        drawEnvironmentControls();
        ImGui::Separator();
        drawLightingControls();
        ImGui::Separator();
        ImGui::BeginChild("LightsScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.lights().size(); ++index) {
            const scene::RenderLight& light = scene_.lights()[index];
            const std::string label = "[" + std::to_string(index) + "] " + light.name + " (" + light.type + ")";
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Light));
        }
        if (scene_.lights().empty()) {
            ImGui::TextDisabled("No punctual lights.");
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Decals (" + std::to_string(scene_.decals().size()) + ")###SceneDecals").c_str())) {
        drawDecalControls();
    }

    if (ImGui::CollapsingHeader(("Shell Furs (" + std::to_string(scene_.shellFurInstances().size()) + ")###SceneShellFurs").c_str())) {
        drawShellFurControls();
    }

    if (ImGui::CollapsingHeader(("Textures (" + std::to_string(scene_.textures().size()) + ")").c_str())) {
        ImGui::BeginChild("TexturesScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.textures().size(); ++index) {
            const scene::RenderTexture& texture = scene_.textures()[index];
            const std::string label = "[" + std::to_string(index) + "] " + texture.name +
                " -> image " + std::to_string(texture.imageIndex);
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Texture));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Images (" + std::to_string(scene_.images().size()) + ")").c_str())) {
        ImGui::BeginChild("ImagesScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.images().size(); ++index) {
            const scene::RenderImage& image = scene_.images()[index];
            const std::string source = image.uri.empty() ? image.name : image.uri;
            const std::string label = "[" + std::to_string(index) + "] " + source;
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Image));
        }
        ImGui::EndChild();
    }
}

void EditorApplication::drawInspectorPanel()
{
    const scene::ConstSceneObject currentObject = selectedSceneObject();
    const auto* instance = selectedRenderNode();
    const auto* materialEdit = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
    const auto selectedMaterials = selectedMaterialIndices();
    const bool editedTargetSelected = materialEdit != nullptr
        ? std::find(selectedMaterials.begin(), selectedMaterials.end(), materialEdit->materialIndex) != selectedMaterials.end()
        : !instance && currentObject && inspectorPropertyEditingObject_ == currentObject.entity();
    if (inspectorPropertyEditing_ &&
        (!inspectorOpen_ || !editedTargetSelected ||
            inspectorPropertyEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        finishActiveInspectorPropertyTransaction();
    }
    if (inspectorTransformEditing_ &&
        (!inspectorOpen_ || instance || !currentObject ||
            inspectorEditingObject_ != currentObject.entity() ||
            inspectorEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        const scene::ConstSceneObject editedObject =
            inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
            ? scene_.sceneGraph().object(inspectorEditingObject_)
            : scene::ConstSceneObject{};
        if (const scene::TransformComponent* editedTransform =
                editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushTransformCommand(
                inspectorEditingObject_,
                inspectorEditingSceneLifetime_,
                inspectorStartLocalMatrix_,
                editedTransform->localMatrix);
        }
        inspectorTransformEditing_ = false;
        inspectorEditingObject_ = scene::kNullSceneEntity;
        inspectorEditingSceneLifetime_ = 0;
    }
    if (!inspectorOpen_) {
        return;
    }
    if (!ImGui::Begin("Inspector", &inspectorOpen_)) {
        finishActiveInspectorPropertyTransaction();
        if (inspectorTransformEditing_) {
            const scene::ConstSceneObject editedObject =
                inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
                ? scene_.sceneGraph().object(inspectorEditingObject_)
                : scene::ConstSceneObject{};
            if (const scene::TransformComponent* editedTransform =
                    editedObject.tryGetComponent<scene::TransformComponent>()) {
                pushTransformCommand(
                    inspectorEditingObject_,
                    inspectorEditingSceneLifetime_,
                    inspectorStartLocalMatrix_,
                    editedTransform->localMatrix);
            }
            inspectorTransformEditing_ = false;
            inspectorEditingObject_ = scene::kNullSceneEntity;
            inspectorEditingSceneLifetime_ = 0;
        }
        ImGui::End();
        return;
    }

    if (ImGui::CollapsingHeader("Viewport Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PushItemWidth(-1.0f);
        ImGui::DragFloat(
            "Movement Speed",
            &viewportCameraSpeed_,
            0.05f,
            kMinViewportCameraSpeed,
            kMaxViewportCameraSpeed,
            "%.2fx",
            ImGuiSliderFlags_AlwaysClamp);
        ImGui::PopItemWidth();
        ImGui::TextDisabled("Hold RMB and scroll to adjust speed quickly.");
    }
    ImGui::Separator();

    if (!scene_.valid()) {
        ImGui::TextDisabled("No scene loaded");
        ImGui::End();
        return;
    }
    if (const auto item = selectedWorldItem()) {
        drawWorldItemInspector(*item);
        ImGui::End();
        return;
    }
    if (const auto* decal = selectedDecal()) {
        const auto name = scene_.decalName(decal->id);
        if (name.empty()) { ImGui::Text("Decal #%u", decal->id); }
        else { ImGui::TextUnformatted(name.data(), name.data() + name.size()); }
        ImGui::Separator();
        drawDecalInspector(*decal);
        ImGui::End();
        return;
    }
    if (const auto* fur = selectedShellFur()) {
        drawShellFurInspector(*fur);
        ImGui::End();
        return;
    }
    const scene::ConstSceneObject selectedObject = currentObject;
    if (sceneSelection_.type == SceneSelectionType::None ||
        (sceneSelection_.index < 0 && !selectedObject)) {
        ImGui::TextDisabled("No selection");
        ImGui::Separator();
        ImGui::TextWrapped("Select an element in the Scene Browser to view its properties.");
        ImGui::End();
        return;
    }

    drawSelectedMaterialInspector();
    drawSelectedNodeShellFurInspector();

    if (instance) {
        ImGui::Text("Local offset: %s", scene::formatVec3(instance->localOffset).c_str());
        const auto& local = instance->localTransform;
        if (affineDeterminant(local) > 0.0f && !matrixHasShear(local)) {
            float position[3], rotation[3], scale[3];
            ImGuizmo::DecomposeMatrixToComponents(local.a, position, rotation, scale);
            ImGui::Text("Local rotation (deg): %s", scene::formatVec3(float3(rotation[0], rotation[1], rotation[2])).c_str());
            ImGui::Text("Local scale: %s", scene::formatVec3(float3(scale[0], scale[1], scale[2])).c_str());
        }
        ImGui::Separator();
    } else if (selectedObject) {
        drawSelectedNodeTransformInspector();
        ImGui::Separator();

        bool drewComponentInspector = false;
        if (selectedObject.hasComponent<scene::CameraComponent>()) {
            drawSelectedCameraComponentInspector();
            drewComponentInspector = true;
        }
        if (selectedObject.hasComponent<scene::LightComponent>()) {
            if (drewComponentInspector) {
                ImGui::Separator();
            }
            drawSelectedLightComponentInspector();
            drewComponentInspector = true;
        }
        if (drewComponentInspector) {
            ImGui::Separator();
        }
    }

    switch (sceneSelection_.type) {
    case SceneSelectionType::Node: {
        if (sceneSelection_.index < 0 ||
            static_cast<size_t>(sceneSelection_.index) >= scene_.nodes().size()) {
            if (const scene::TagComponent* tag =
                    selectedObject.tryGetComponent<scene::TagComponent>()) {
                ImGui::Text("Object: %s", tag->name.c_str());
            } else {
                ImGui::Text("Object: %u", static_cast<uint32_t>(sceneSelection_.object));
            }
            ImGui::TextDisabled("Runtime object (no source node)");
            break;
        }
        const scene::SceneNode& node = scene_.nodes()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Node: %s", node.name.c_str());
        ImGui::Separator();
        ImGui::Text("Index: %d", sceneSelection_.index);
        ImGui::Text("Parent: %d", node.parent);
        ImGui::Text("Mesh: %d", node.meshIndex);
        ImGui::Text("Camera: %d", node.cameraIndex);
        ImGui::Text("Light: %d", node.lightIndex);
        ImGui::Text("Visible: %s", node.visible ? "true" : "false");
        const float3 translation(node.worldMatrix.a03, node.worldMatrix.a13, node.worldMatrix.a23);
        ImGui::Text("World translation: %s", scene::formatVec3(translation).c_str());
        break;
    }
    case SceneSelectionType::Mesh: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.meshes().size()) {
            break;
        }
        const scene::SceneMesh& mesh = scene_.meshes()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Mesh: %s", mesh.name.c_str());
        ImGui::Separator();
        ImGui::Text("Index: %d", sceneSelection_.index);
        ImGui::Text("Primitives: %llu", static_cast<unsigned long long>(mesh.primitiveCount));
        break;
    }
    case SceneSelectionType::RenderPrimitive: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.renderPrimitives().size()) {
            break;
        }
        const scene::RenderPrimitive& primitive = scene_.renderPrimitives()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Primitive: %s", primitive.name.c_str());
        ImGui::Separator();
        ImGui::Text("Mesh: %d", primitive.meshIndex);
        ImGui::Text("Primitive: %d", primitive.primitiveIndex);
        ImGui::Text("Material: %d", instance ? instance->materialIndex : primitive.materialIndex);
        ImGui::Text("Vertices: %llu", static_cast<unsigned long long>(primitive.vertexCount));
        ImGui::Text("Indices: %llu", static_cast<unsigned long long>(primitive.indexCount));
        ImGui::Text("Triangles: %llu", static_cast<unsigned long long>(primitive.triangleCount));
        ImGui::Text("Meshlet Clusters: %zu", primitive.meshletClusters.size());
        ImGui::Text("Meshlet Vertex References: %zu", primitive.meshletVertices.size());
        ImGui::Text("Meshlet Triangle Indices: %zu", primitive.meshletTriangles.size());
        ImGui::Text("Meshlet LOD Levels: %zu", primitive.meshletLodLevels.size());
        ImGui::Text("Meshlet LOD Groups: %zu", primitive.meshletLodGroups.size());
        ImGui::Text("Meshlet LOD Clusters: %zu", primitive.meshletLodClusters.size());
        ImGui::Text("Meshlet LOD Vertex References: %zu", primitive.meshletLodVertices.size());
        ImGui::Text("Meshlet LOD Triangle Indices: %zu", primitive.meshletLodTriangles.size());
        if (primitive.localBounds.valid) {
            ImGui::Text("Bounds min: %s", scene::formatVec3(primitive.localBounds.min).c_str());
            ImGui::Text("Bounds max: %s", scene::formatVec3(primitive.localBounds.max).c_str());
        }
        break;
    }
    case SceneSelectionType::Material: {
        // The editable material section is shared with node/mesh selection above.
        break;
    }
    case SceneSelectionType::Camera: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.cameras().size()) {
            ImGui::TextDisabled("Camera render snapshot is unavailable; properties are read-only.");
            break;
        }
        const scene::RenderCamera& camera = scene_.cameras()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::TextUnformatted("Derived camera pose (read-only)");
        ImGui::Text("Eye: %s", scene::formatVec3(camera.eye).c_str());
        ImGui::Text("Center: %s", scene::formatVec3(camera.center).c_str());
        ImGui::Text("Up: %s", scene::formatVec3(camera.up).c_str());
        if (ImGui::Button("Use as Viewport Camera")) {
            applySceneCamera(camera);
        }
        if (!selectedObject || !selectedObject.hasComponent<scene::CameraComponent>()) {
            ImGui::TextDisabled("The render snapshot has no editable CameraComponent owner.");
        }
        break;
    }
    case SceneSelectionType::Light: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.lights().size()) {
            ImGui::TextDisabled("Light render snapshot is unavailable; properties are read-only.");
            break;
        }
        const scene::RenderLight& light = scene_.lights()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::TextUnformatted("Derived light pose (read-only)");
        ImGui::Text(
            "World position: %.3f, %.3f, %.3f",
            light.worldMatrix.a03,
            light.worldMatrix.a13,
            light.worldMatrix.a23);
        if (!selectedObject || !selectedObject.hasComponent<scene::LightComponent>()) {
            ImGui::TextDisabled("The render snapshot has no editable LightComponent owner.");
        }
        break;
    }
    case SceneSelectionType::Texture: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.textures().size()) {
            break;
        }
        const scene::RenderTexture& texture = scene_.textures()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Texture: %s", texture.name.c_str());
        ImGui::Separator();
        ImGui::Text("Image: %d", texture.imageIndex);
        ImGui::Text("Sampler: %d", texture.samplerIndex);
        break;
    }
    case SceneSelectionType::Image: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.images().size()) {
            break;
        }
        const scene::RenderImage& image = scene_.images()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Image: %s", image.name.c_str());
        ImGui::Separator();
        ImGui::TextWrapped("URI: %s", image.uri.empty() ? "-" : image.uri.c_str());
        ImGui::Text("MIME: %s", image.mimeType.empty() ? "-" : image.mimeType.c_str());
        ImGui::Text("Buffer View: %d", image.bufferView);
        ImGui::Text("Embedded bytes: %zu", image.encodedData.size());
        break;
    }
    case SceneSelectionType::WorldItem:
    case SceneSelectionType::Decal:
    case SceneSelectionType::ShellFur:
    case SceneSelectionType::None:
        break;
    }

    ImGui::End();
}

void EditorApplication::drawStatisticsPanel()
{
    if (!statisticsOpen_) {
        return;
    }
    if (!ImGui::Begin("Statistics", &statisticsOpen_)) {
        ImGui::End();
        return;
    }

    const bool hasGraphMemoryStats = graphExecutor_ != nullptr && graphExecutor_->compiled();
    if (hasGraphMemoryStats) {
        const auto& textureMemory = graphExecutor_->textureMemoryStats();
        drawGraphMemoryStats(textureMemory, "texture", "textures", textureMemory.textureCount,
            textureMemory.transientTextureCount, textureMemory.pinnedTextureCount, textureMemory.eligibleTextureCount,
            textureMemory.aliasedTextureCount, textureMemory.unknownTextureCount);
        const auto& bufferMemory = graphExecutor_->bufferMemoryStats();
        drawGraphMemoryStats(bufferMemory, "buffer", "buffers", bufferMemory.bufferCount,
            bufferMemory.transientBufferCount, bufferMemory.pinnedBufferCount, bufferMemory.eligibleBufferCount,
            bufferMemory.aliasedBufferCount, bufferMemory.unknownBufferCount);
    }

    const scene::Scene* statisticsScene = &scene_;
    if (!statisticsScene->valid()) {
        if (const auto* gpuScene = subsystemHost_.get<render::GPUSceneSubsystem>();
            gpuScene && gpuScene->sourceOverride()) {
            statisticsScene = gpuScene->sourceOverride();
        }
    }
    if (!statisticsScene->valid()) {
        ImGui::TextDisabled("No scene loaded");
        ImGui::End();
        return;
    }

    ImGui::TextDisabled("Geometry streaming details: Profiler / Streaming");
    const scene::SceneStats& stats = statisticsScene->stats();
    if (ImGui::BeginTable("SceneStatisticsTable", 2, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Property", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, 96.0f * mainScale_);
        ImGui::TableHeadersRow();

        auto addStat = [](const char* label, uint64_t value) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(label);
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%llu", static_cast<unsigned long long>(value));
        };
        addStat("Nodes", statisticsScene->nodes().size());
        addStat("Meshes", stats.meshCount);
        addStat("Render Nodes", stats.renderNodeCount);
        addStat("Render Primitives", stats.primitiveCount);
        addStat("Materials", stats.materialCount);
        addStat("Triangles", stats.triangleCount);
        addStat("Meshlet Clusters", stats.meshletClusterCount);
        addStat("Meshlet Vertex References", stats.meshletVertexReferenceCount);
        addStat("Meshlet Triangle Indices", stats.meshletTriangleIndexCount);
        addStat("Meshlet LOD Levels", stats.meshletLodLevelCount);
        addStat("Meshlet LOD Groups", stats.meshletLodGroupCount);
        addStat("Meshlet LOD Clusters", stats.meshletLodClusterCount);
        addStat("Meshlet LOD Vertex References", stats.meshletLodVertexReferenceCount);
        addStat("Meshlet LOD Triangle Indices", stats.meshletLodTriangleIndexCount);
        addStat("Lights", statisticsScene->lights().size());
        addStat("Textures", stats.textureCount);
        addStat("Images", stats.imageCount);
        ImGui::EndTable();
    }

    const scene::Bounds& bounds = statisticsScene->bounds();
    ImGui::Separator();
    if (bounds.valid) {
        ImGui::Text("Bounds min: %s", scene::formatVec3(bounds.min).c_str());
        ImGui::Text("Bounds max: %s", scene::formatVec3(bounds.max).c_str());
    } else {
        ImGui::TextDisabled("Bounds: unavailable");
    }

    if (ImGui::Button("Copy to Clipboard")) {
        ImGui::LogToClipboard();
        ImGui::LogText("Scene Statistics:\n");
        ImGui::LogText("Nodes: %zu\n", statisticsScene->nodes().size());
        ImGui::LogText("Meshes: %llu\n", static_cast<unsigned long long>(stats.meshCount));
        ImGui::LogText("Render Nodes: %llu\n", static_cast<unsigned long long>(stats.renderNodeCount));
        ImGui::LogText("Render Primitives: %llu\n", static_cast<unsigned long long>(stats.primitiveCount));
        ImGui::LogText("Materials: %llu\n", static_cast<unsigned long long>(stats.materialCount));
        ImGui::LogText("Triangles: %llu\n", static_cast<unsigned long long>(stats.triangleCount));
        ImGui::LogText("Meshlet Clusters: %llu\n", static_cast<unsigned long long>(stats.meshletClusterCount));
        ImGui::LogText(
            "Meshlet Vertex References: %llu\n",
            static_cast<unsigned long long>(stats.meshletVertexReferenceCount));
        ImGui::LogText(
            "Meshlet Triangle Indices: %llu\n",
            static_cast<unsigned long long>(stats.meshletTriangleIndexCount));
        ImGui::LogText("Meshlet LOD Levels: %llu\n", static_cast<unsigned long long>(stats.meshletLodLevelCount));
        ImGui::LogText("Meshlet LOD Groups: %llu\n", static_cast<unsigned long long>(stats.meshletLodGroupCount));
        ImGui::LogText("Meshlet LOD Clusters: %llu\n", static_cast<unsigned long long>(stats.meshletLodClusterCount));
        ImGui::LogText(
            "Meshlet LOD Vertex References: %llu\n",
            static_cast<unsigned long long>(stats.meshletLodVertexReferenceCount));
        ImGui::LogText(
            "Meshlet LOD Triangle Indices: %llu\n",
            static_cast<unsigned long long>(stats.meshletLodTriangleIndexCount));
        ImGui::LogText("Lights: %zu\n", statisticsScene->lights().size());
        ImGui::LogText("Textures: %llu\n", static_cast<unsigned long long>(stats.textureCount));
        ImGui::LogText("Images: %llu\n", static_cast<unsigned long long>(stats.imageCount));
        if (hasGraphMemoryStats) {
            const auto& textureMemory = graphExecutor_->textureMemoryStats();
            logGraphMemoryStats(textureMemory, "texture", "textures", textureMemory.textureCount,
                textureMemory.transientTextureCount, textureMemory.pinnedTextureCount, textureMemory.eligibleTextureCount,
                textureMemory.aliasedTextureCount, textureMemory.unknownTextureCount);
            const auto& bufferMemory = graphExecutor_->bufferMemoryStats();
            logGraphMemoryStats(bufferMemory, "buffer", "buffers", bufferMemory.bufferCount,
                bufferMemory.transientBufferCount, bufferMemory.pinnedBufferCount, bufferMemory.eligibleBufferCount,
                bufferMemory.aliasedBufferCount, bufferMemory.unknownBufferCount);
        }

        ImGui::LogFinish();
    }

    ImGui::End();
}


bool EditorApplication::drawRuntimeSettingsForNode(
    render::RenderGraphNode& node,
    bool hideCameraSettings,
    bool showEmptyMessage)
{
    std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node.type);
    if (pass == nullptr) {
        if (showEmptyMessage) {
            ImGui::TextDisabled("No runtime settings for this pass.");
        }
        return false;
    }

    const auto effective = effectiveNodeProperties(node);
    pass->setProperties(effective);
    std::vector<render::RenderGraphRuntimeSetting> settings = pass->runtimeSettings();
    if (node.type == "VisibilityBufferDeferredPass") {
        for (const auto& edge : renderGraph_.edges()) {
            if (edge.dstPass != node.name || edge.dstField != "shadow") { continue; }
            const auto* source = renderGraph_.findNode(edge.srcPass);
            if (source != nullptr && (source->type == "RayTracedShadowPass" || source->type == "ScreenSpaceShadowPass")) {
                auto shadowPass = render::createRenderGraphPass(source->type);
                const auto shadowSettings = shadowPass->runtimeSettings();
                std::erase_if(settings, [&](const auto& setting) {
                    return std::any_of(shadowSettings.begin(), shadowSettings.end(),
                        [&](const auto& shadowSetting) { return setting.key == shadowSetting.key; });
                });
                ImGui::TextWrapped("Shadow controls: %s", source->name.c_str());
            }
            break;
        }
    }
    hideCameraSettings = hideCameraSettings || !render::renderGraphUsesLocalView(effective);
    if (!hasVisibleRuntimeSettings(settings, hideCameraSettings)) {
        if (showEmptyMessage) {
            ImGui::TextDisabled("No runtime settings for this pass.");
        }
        return false;
    }

    std::string shadowLightStatus;
    for (auto& setting : settings) {
        if (setting.key != "shadowLightIndex") { continue; }
        const scene::Scene* source = renderWorld_.scene();
        if (graphExecutor_ != nullptr && graphExecutor_->subsystemHost() != nullptr) {
            const auto* gpuScene = graphExecutor_->subsystemHost()->get<render::GPUSceneSubsystem>();
            if (gpuScene != nullptr && gpuScene->sourceOverride() != nullptr) { source = gpuScene->sourceOverride(); }
        }
        const auto lighting = render::resolveSceneLighting(source, &renderWorld_);
        const auto lights = render::buildScreenSpaceShadowLightRecords(source, lighting,
            render::resolveWorldEnvironment(source, &renderWorld_));
        const auto slotLabel = [&](uint32_t slot) {
            const auto& light = lights[slot];
            if (light.isCelestial) { return std::string(slot == 0 ? "Sun" : "Moon"); }
            std::string label = "Local slot " + std::to_string(slot - environment::kCelestialLightCount) + " - " +
                (light.local.directionType[3] < 1.5f ? "Point" : "Spot");
            const size_t nativeCount = source != nullptr ? source->lights().size() : 0;
            const size_t localSlot = slot - environment::kCelestialLightCount;
            if (localSlot >= nativeCount && localSlot - nativeCount < lighting.lights.size()) {
                label += " - " + lighting.lights[localSlot - nativeCount].name;
            }
            return label;
        };
        const uint32_t automatic = render::selectScreenSpaceShadowLight(lights, -1);
        const int requested = intValueOr(runtimeSettingValue(node, setting), -1);
        const uint32_t selected = render::selectScreenSpaceShadowLight(lights, requested);
        setting.type = render::RenderGraphRuntimeSettingType::Enum;
        setting.label = "Shadow Light";
        setting.options = {{automatic == UINT32_MAX ? "Auto (-1): no active light"
            : "Auto (-1): " + slotLabel(automatic), -1}};
        for (uint32_t i = 0; i < lights.size(); ++i) {
            if (lights[i].enabled) { setting.options.push_back({slotLabel(i), i}); }
        }
        shadowLightStatus = selected == UINT32_MAX ? "No active shadow light." : "Resolved: " + slotLabel(selected);
        if (requested >= 0 && selected != static_cast<uint32_t>(requested)) {
            shadowLightStatus = "Slot " + std::to_string(requested) + " is unavailable; using Auto. " + shadowLightStatus;
        }
    }

    render::RenderGraphProperties runtimeProperties = node.runtimeProperties.is_object()
        ? node.runtimeProperties
        : render::RenderGraphProperties::object();
    bool changed = false;
    bool invalidateHistory = false;
    bool rebuildGraph = false;
    bool cameraChanged = false;
    bool visibilityChanged = false;
    ImGui::PushID(static_cast<int>(node.id));
    for (const render::RenderGraphRuntimeSetting& setting : settings) {
        if (hideCameraSettings && isCameraRuntimeSetting(setting)) {
            continue;
        }

        ImGui::PushID(setting.key.c_str());
        render::RenderGraphProperties newValue;
        if (drawRuntimeSettingControl(setting, runtimeSettingValue(node, setting), newValue)) {
            setNestedProperty(runtimeProperties, setting.key, std::move(newValue));
            changed = true;
            visibilityChanged = visibilityChanged || (node.type == "VisibilityBufferPass" && setting.key == "visualization");
            invalidateHistory = invalidateHistory || setting.invalidateHistory;
            rebuildGraph = rebuildGraph || setting.rebuildGraph;
            cameraChanged = cameraChanged || isCameraRuntimeSetting(setting);
        }
        if (setting.key == "shadowLightIndex" && !shadowLightStatus.empty()) {
            ImGui::TextWrapped("%s", shadowLightStatus.c_str());
        }
        ImGui::PopID();
    }
    if (node.type == "VolumetricCloudViewPass" && scene_.valid() &&
        scene_.worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere &&
        ImGui::TreeNodeEx("Scene cloud settings", ImGuiTreeNodeFlags_DefaultOpen)) {
        const auto& current = scene_.worldEnvironment();
        auto weather = current.weather;
        if (drawCloudControls(weather, current.atmosphere)) {
            auto world = current;
            world.weather = weather;
            applyWorldEnvironmentEdit(std::move(world));
        }
        ImGui::TreePop();
    }
    ImGui::PopID();

    if (changed) {
        renderGraph_.setNodeRuntimeProperties(node.id, std::move(runtimeProperties));
        if (cameraChanged) {
            // Explicit local views retain their legacy per-node settings.
            invalidateHistory = true;
        }
        if (invalidateHistory) {
            historyResources_.invalidateAll();
        }
        if (rebuildGraph) {
            renderGraph_.markDirty();
            viewportPreviewValid_ = false;
        }
        if (graphExecutor_ != nullptr && !renderGraph_.dirty()) {
            graphExecutor_->syncRuntimeProperties(renderGraph_);
        }
        viewportPreviewNeedsRender_ = true;
        renderGraphStatus_ = "Updated runtime setting";
        if (visibilityChanged) { pendingVisibilityPreviewNodeId_ = node.id; }
    }

    return true;
}

void EditorApplication::drawCameraControls()
{
    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    render::RenderGraphProperties& camera = properties["camera"];

    bool changed = false;
    const float labelWidth = 64.0f * mainScale_;

    if (ImGui::CollapsingHeader("Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
        std::string projection = camera["projection"].get<std::string>();
        int projectionType = projection == "orthographic" ? 1 : 0;

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Type");
        ImGui::SameLine(labelWidth);
        if (ImGui::RadioButton("Perspective", projectionType == 0)) {
            projectionType = 0;
            changed = true;
        }
        ImGui::SameLine();
        if (ImGui::RadioButton("Orthographic", projectionType == 1)) {
            projectionType = 1;
            changed = true;
        }

        float fovDegrees = camera["fovDegrees"].get<float>();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("FOV");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::SliderFloat("##CameraFOV", &fovDegrees, 1.0f, 120.0f, "%.1f")) {
            camera["fovDegrees"] = std::clamp(fovDegrees, 1.0f, 120.0f);
            changed = true;
        }
        ImGui::PopItemWidth();

        float zClip[2] = {
            camera["znear"].get<float>(),
            camera["zfar"].get<float>(),
        };
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Z-Clip");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat2("##CameraZClip", zClip, "%.6f")) {
            zClip[0] = std::max(zClip[0], 0.0001f);
            zClip[1] = std::max(zClip[1], zClip[0] + 0.0001f);
            camera["znear"] = zClip[0];
            camera["zfar"] = zClip[1];
            changed = true;
        }
        ImGui::PopItemWidth();

        camera["projection"] = projectionType == 1 ? "orthographic" : "perspective";
    }

    if (ImGui::CollapsingHeader("Position", ImGuiTreeNodeFlags_DefaultOpen)) {
        float eye[3] = {};
        float center[3] = {};
        float up[3] = {};
        readVec3Property(camera, "eye", eye);
        readVec3Property(camera, "center", center);
        readVec3Property(camera, "up", up);

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Eye");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat3("##CameraEye", eye, "%.6f")) {
            storeVec3Property(camera, "eye", eye);
            changed = true;
        }
        ImGui::PopItemWidth();

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Center");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat3("##CameraCenter", center, "%.6f")) {
            storeVec3Property(camera, "center", center);
            changed = true;
        }
        ImGui::PopItemWidth();

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Up");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat3("##CameraUp", up, "%.6f")) {
            storeVec3Property(camera, "up", up);
            changed = true;
        }
        ImGui::PopItemWidth();
    }

    if (changed) {
        applyViewportCameraProperties(std::move(properties), "Updated render camera");
    }
}

void EditorApplication::applyWorldEnvironmentEdit(environment::WorldEnvironment world)
{
    const bool removedVolume = world.volumetricFog.localVolumes.size() <
        scene_.worldEnvironment().volumetricFog.localVolumes.size();
    if (!environment::validWorldEnvironment(world)) {
        renderGraphStatus_ = "World environment edit rejected: invalid clock, location, medium or weather; "
            "active clouds must fit inside the atmosphere. Previous values were preserved.";
    } else if (scene_.setWorldEnvironment(std::move(world))) {
        if (removedVolume) { discardRemovedWorldItemEdits(); }
        renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
        sceneNonTransformDirty_ = true;
        updateSceneDirtyState();
        viewportPreviewNeedsRender_ = true;
        renderGraphStatus_ = "Updated world environment";
    }
}

void EditorApplication::drawEnvironmentControls()
{
    render::EnvironmentSettings environment = renderWorld_.environment();
    bool changed = false;
    ImGui::TextUnformatted("Environment");
    ImGui::PushID("SceneEnvironment");

    auto celestialEnvironment = scene_.worldEnvironment();
    bool celestialChanged = false;
    const environment::PhysicalEnvironmentPreset* appliedEnvironmentPreset = nullptr;
    int sourceIndex = celestialEnvironment.source == environment::EnvironmentSource::PhysicalAtmosphere ? 1 : 0;
    ImGui::BeginDisabled(!scene_.valid());
    if (ImGui::Combo("Source", &sourceIndex, "HDRI\0Physical atmosphere\0")) {
        celestialEnvironment.source = sourceIndex == 1
            ? environment::EnvironmentSource::PhysicalAtmosphere : environment::EnvironmentSource::HDRI;
        auto& weather = celestialEnvironment.weather;
        const float atmosphereHeight = celestialEnvironment.atmosphere.topRadiusKm -
            celestialEnvironment.atmosphere.bottomRadiusKm;
        if (sourceIndex == 1 && weather.cloudEnabled && weather.cloudCoverage > 0.0f &&
            weather.cloudDensity > 0.0f && weather.cloudExtinctionPerKm > 0.0f &&
            weather.cloudTopAltitudeKm > atmosphereHeight) {
            weather.cloudTopAltitudeKm = atmosphereHeight;
            weather.cloudBaseAltitudeKm = std::min(weather.cloudBaseAltitudeKm,
                std::nextafter(atmosphereHeight, 0.0f));
        }
        if (sourceIndex == 1) {
            for (auto* celestialLight : {&celestialEnvironment.sun, &celestialEnvironment.moon}) {
                if (celestialLight->irradianceMode == environment::CelestialIrradianceMode::Photometric &&
                    !environment::validPhysicalCelestialTOA(*celestialLight)) {
                    celestialLight->illuminance = std::min(celestialLight->illuminance,
                        environment::maxPhysicalIlluminanceForColor(celestialLight->color));
                    celestialLight->topOfAtmosphereIrradiance = environment::celestialPhotometricToSpectrum(
                        celestialLight->color, celestialLight->illuminance);
                }
            }
        }
        celestialChanged = true;
    }
    ImGui::EndDisabled();
    const bool physicalAtmosphere = celestialEnvironment.source == environment::EnvironmentSource::PhysicalAtmosphere;

    if (!physicalAtmosphere) {
        if (ImGui::Checkbox("HDRI lighting enabled", &environment.enabled)) {
            changed = true;
        }
        ImGui::SameLine();
    }
    if (ImGui::Checkbox("Background visible", &environment.visible)) {
        changed = true;
    }

    if (!physicalAtmosphere) {
        ensureDiscoveredEnvironmentPaths();
        if (environmentPathBufferSynced_ != environment.path) {
            const std::string displayPath = environment.path.empty()
                ? std::string()
                : displayPathForProperty(environment.path);
            copyToBuffer(displayPath, environmentPathBuffer_, sizeof(environmentPathBuffer_));
            environmentPathBufferSynced_ = environment.path;
        }

        const std::string presetPreview = environment.path.empty()
            ? std::string("(Procedural sky)")
            : environment.path.filename().string();
        if (ImGui::BeginCombo("HDRI preset", presetPreview.c_str())) {
            if (ImGui::Selectable("(Procedural sky)", environment.path.empty())) {
                clearEnvironmentPath();
                ImGui::EndCombo();
                ImGui::PopID();
                return;
            }
            for (const std::filesystem::path& candidate : discoveredEnvironmentPaths_) {
                const std::string label = displayPathForProperty(candidate);
                std::error_code eqError;
                const bool selected = !environment.path.empty() &&
                    (candidate == environment.path ||
                        std::filesystem::equivalent(candidate, environment.path, eqError));
                if (ImGui::Selectable(label.c_str(), selected)) {
                    setEnvironmentPath(candidate);
                    ImGui::EndCombo();
                    ImGui::PopID();
                    return;
                }
            }
            ImGui::EndCombo();
        }

        ImGui::PushItemWidth(-1.0f);
        const bool submittedPath = ImGui::InputTextWithHint(
            "##HDRIPathInput",
            "Drop or enter .exr / .hdr path...",
            environmentPathBuffer_,
            sizeof(environmentPathBuffer_),
            ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::PopItemWidth();
        if (submittedPath) {
            const std::string entered(environmentPathBuffer_);
            if (entered.empty()) {
                clearEnvironmentPath();
            } else {
                setEnvironmentPath(std::filesystem::path(entered));
            }
            ImGui::PopID();
            return;
        }
        if (ImGui::Button("Browse...")) {
            chooseEnvironmentFile();
            ImGui::PopID();
            return;
        }
        ImGui::SameLine();
        if (ImGui::Button("Load")) {
            const std::string entered(environmentPathBuffer_);
            if (entered.empty()) {
                clearEnvironmentPath();
            } else {
                setEnvironmentPath(std::filesystem::path(entered));
            }
            ImGui::PopID();
            return;
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(environment.path.empty());
        if (ImGui::Button("Reload")) {
            reloadEnvironmentMap();
        }
        ImGui::SameLine();
        if (ImGui::Button("Clear")) {
            clearEnvironmentPath();
            ImGui::EndDisabled();
            ImGui::PopID();
            return;
        }
        ImGui::EndDisabled();

        if (const auto* envSubsystem = subsystemHost_.get<render::EnvironmentLightingSubsystem>()) {
            const auto& snap = envSubsystem->snapshot();
            if (snap.status == render::EnvironmentLightingStatus::Loading) {
                ImGui::TextColored(ImVec4(0.95f, 0.80f, 0.30f, 1.0f), "Status: Loading HDRI...");
            } else if (snap.status == render::EnvironmentLightingStatus::Degraded && !snap.error.empty()) {
                ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "Error: %s", snap.error.c_str());
            } else if (snap.mapAvailable) {
                ImGui::TextDisabled("Status: Ready (%ux%u)", snap.width, snap.height);
            } else {
                ImGui::TextDisabled("Status: Procedural sky");
            }
        }

        static constexpr std::array<std::pair<const char*, render::ColorSpaceDesc>, 5> kEnvironmentColorSpaces{{
            {"Linear Rec.709 (D65)", render::kLinearRec709},
            {"ACEScg (AP1 D60)", render::kACEScg},
            {"sRGB (LDR)", render::ksRGB},
            {"Linear Rec.2020 (D65)", {render::ColorPrimaries::Rec2020, render::WhitePoint::D65, render::TransferFunction::Linear}},
            {"Linear AP0 (ACES)", {render::ColorPrimaries::ACESAP0, render::WhitePoint::ACESD60, render::TransferFunction::Linear}},
        }};
        int colorSpaceIndex = 0;
        for (size_t i = 0; i < kEnvironmentColorSpaces.size(); ++i) {
            if (environment.sourceColorSpace == kEnvironmentColorSpaces[i].second) {
                colorSpaceIndex = static_cast<int>(i);
                break;
            }
        }
        if (ImGui::BeginCombo("Color space", kEnvironmentColorSpaces[colorSpaceIndex].first)) {
            for (size_t i = 0; i < kEnvironmentColorSpaces.size(); ++i) {
                const bool selected = static_cast<int>(i) == colorSpaceIndex;
                if (ImGui::Selectable(kEnvironmentColorSpaces[i].first, selected)) {
                    environment.sourceColorSpace = kEnvironmentColorSpaces[i].second;
                    environment.sourceColorSpaceExplicit = true;
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }

        ImGui::PushItemWidth(-1.0f);
        const float dragSpeed = std::max(environment.intensity * 0.01f, 0.01f);
        if (ImGui::DragFloat("HDRI intensity", &environment.intensity, dragSpeed, 0.0f, 100000.0f, "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            environment.intensity = std::max(environment.intensity, 0.0f);
            changed = true;
        }
        float rotationWrapped = std::fmod(environment.rotationDegrees, 360.0f);
        if (rotationWrapped < 0.0f) { rotationWrapped += 360.0f; }
        if (ImGui::SliderFloat("HDRI rotation", &rotationWrapped, 0.0f, 360.0f, "%.1f deg")) {
            environment.rotationDegrees = rotationWrapped;
            changed = true;
        }
        ImGui::PopItemWidth();
    }
    ImGui::BeginDisabled(!scene_.valid());
    if (physicalAtmosphere) {
        const auto presets = environment::physicalEnvironmentPresets();
        const auto* matchedPreset = environment::findMatchingPhysicalEnvironmentPreset(
            celestialEnvironment, scene_.lighting().exposureEV100, syncEnvironmentPresetExposure_);
        if (ImGui::BeginCombo("Environment preset", matchedPreset ? matchedPreset->label : "Custom")) {
            for (const auto& preset : presets) {
                const bool selected = matchedPreset == &preset;
                if (ImGui::Selectable(preset.label, selected)) {
                    environment::applyPhysicalEnvironmentPreset(celestialEnvironment, preset);
                    appliedEnvironmentPreset = &preset;
                    celestialChanged = true;
                }
                if (preset.description && preset.description[0] != '\0') {
                    ImGui::SetItemTooltip("%s", preset.description);
                }
            }
            ImGui::EndCombo();
        }
        ImGui::Checkbox("Sync exposure with preset", &syncEnvironmentPresetExposure_);
        ImGui::SetItemTooltip("Updates Manual EV100, resets exposure compensation, and ensures auto-exposure bounds cover the preset.");
    }
    if (ImGui::TreeNode("Astronomy and clock")) {
        int astronomyMode = static_cast<int>(celestialEnvironment.astronomy.mode);
        if (ImGui::Combo("Celestial mode", &astronomyMode, "Manual\0Simplified day cycle\0Astronomical\0")) {
            celestialEnvironment.astronomy.mode = static_cast<environment::AstronomyMode>(astronomyMode);
            celestialChanged = true;
        }
        celestialChanged |= ImGui::InputDouble("Start UTC Julian date", &celestialEnvironment.time.julianDateUTC,
            0.01, 1.0, "%.8f");
        celestialChanged |= ImGui::Checkbox("Clock paused", &celestialEnvironment.time.paused);
        const double minimumTimeScale = -1e9, maximumTimeScale = 1e9;
        celestialChanged |= ImGui::DragScalar("Sim seconds / real second", ImGuiDataType_Double,
            &celestialEnvironment.time.timeScale, 1.0f, &minimumTimeScale, &maximumTimeScale, "%.3f",
            ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::InputDouble("Latitude (north degrees)", &celestialEnvironment.astronomy.latitudeDegrees,
            0.1, 1.0, "%.6f");
        celestialChanged |= ImGui::InputDouble("Longitude (east degrees)", &celestialEnvironment.astronomy.longitudeDegrees,
            0.1, 1.0, "%.6f");
        celestialChanged |= ImGui::SliderFloat("Lunar albedo", &celestialEnvironment.astronomy.moonAlbedo,
            0.0f, 1.0f, "%.3f");
        const auto evaluated = renderWorld_.environmentSnapshot();
        ImGui::Text("Runtime UTC JD: %.8f", evaluated.evaluatedAstronomy.julianDateUTC);
        if (ImGui::Button("Use runtime UTC as start")) {
            celestialEnvironment.time.julianDateUTC = evaluated.evaluatedAstronomy.julianDateUTC;
            celestialChanged = true;
        }
        if (evaluated.evaluatedAstronomy.automatic) {
            ImGui::Text("Moon illuminated: %.1f%%; phase angle: %.2f deg",
                100.0f * evaluated.evaluatedAstronomy.moonIlluminatedFraction,
                57.295779513f * evaluated.evaluatedAstronomy.moonPhaseAngleRadians);
            ImGui::Text("Moon distance: %.1f km; integrated phase: %.4f",
                evaluated.evaluatedAstronomy.moonDistanceKm, evaluated.evaluatedAstronomy.moonLambertPhase);
        }
        ImGui::TextUnformatted("World frame: X east, Y up, Z north. UTC date range: 1900-2100.");
        ImGui::TreePop();
    }
    const bool automaticCelestial = celestialEnvironment.astronomy.mode != environment::AstronomyMode::Manual;
    const auto evaluatedEnvironment = renderWorld_.environmentSnapshot();
    for (auto entry : {std::pair{"Sun", &celestialEnvironment.sun},
                      std::pair{"Moon", &celestialEnvironment.moon}}) {
        auto& light = *entry.second;
        const bool isMoon = entry.second == &celestialEnvironment.moon;
        if (ImGui::TreeNode(entry.first)) {
            const auto& evaluatedLight = evaluatedEnvironment.celestial[isMoon ? 1 : 0];
            celestialChanged |= drawCelestialLightControls(
                light, evaluatedLight, celestialEnvironment.atmosphere,
                celestialEnvironment.source, isMoon, automaticCelestial);
            ImGui::TreePop();
        }
    }
    if (physicalAtmosphere && ImGui::TreeNode("Weather and clouds")) {
        auto& weather = celestialEnvironment.weather;
        celestialChanged |= drawCloudControls(celestialEnvironment.weather, celestialEnvironment.atmosphere);
        celestialChanged |= ImGui::DragFloat("Aerosol density", &weather.aerosolDensity,
            0.01f, 0.0f, 100.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::SliderFloat("Humidity", &weather.humidity, 0.0f, 1.0f, "%.3f");
        celestialChanged |= ImGui::SliderFloat("Precipitation state", &weather.precipitation, 0.0f, 1.0f, "%.3f");
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Volumetric fog")) {
        auto& fog = celestialEnvironment.volumetricFog;
        celestialChanged |= ImGui::Checkbox("Enabled", &fog.enabled);
        celestialChanged |= ImGui::DragFloat("Fog height (m)", &fog.heightMeters, 0.1f);
        celestialChanged |= ImGui::DragFloat("Density", &fog.density, 0.005f, 0.0f, 10.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Height falloff", &fog.heightFalloff, 0.005f, 0.0f, 2.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        if (ImGui::TreeNode("Second height layer")) {
            celestialChanged |= ImGui::DragFloat("Height offset (m)", &fog.secondHeightOffsetMeters, 0.1f);
            celestialChanged |= ImGui::DragFloat("Density", &fog.secondDensity, 0.005f, 0.0f, 10.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
            celestialChanged |= ImGui::DragFloat("Height falloff", &fog.secondHeightFalloff, 0.005f, 0.0f, 2.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::TreePop();
        }
        celestialChanged |= ImGui::ColorEdit3("Albedo", &fog.albedo.x, ImGuiColorEditFlags_Float);
        celestialChanged |= ImGui::ColorEdit3("Emissive", &fog.emissive.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
        celestialChanged |= ImGui::InputFloat("Extinction scale", &fog.extinctionScale);
        celestialChanged |= ImGui::SliderFloat("Scattering distribution", &fog.scatteringDistribution, -0.99f, 0.99f);
        celestialChanged |= ImGui::InputFloat("Sun scattering intensity", &fog.directionalScatteringIntensity);
        celestialChanged |= ImGui::InputFloat("Sky scattering intensity (without Lumen)", &fog.skyLightVolumetricScatteringIntensity);
        celestialChanged |= ImGui::DragFloat("Sky occlusion distance (m)", &fog.skyOcclusionMaxDistanceMeters,
            0.1f, 0.02f, 30.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::InputFloat("View distance (m)", &fog.distanceMeters);
        celestialChanged |= ImGui::InputFloat("Start distance (m)", &fog.startDistanceMeters);
        celestialChanged |= ImGui::InputFloat("Near fade distance (m)", &fog.nearFadeInDistanceMeters);
        if (ImGui::TreeNode("Local fog volumes")) {
            ImGui::TextWrapped("Enable local fog volumes on the Volumetric Fog render pass to inject these spheres.");
            if (ImGui::Button("Add volume")) {
                fog.localVolumes.emplace_back();
                celestialChanged = true;
            }
            for (size_t index = 0; index < fog.localVolumes.size(); ++index) {
                auto& volume = fog.localVolumes[index];
                ImGui::PushID(static_cast<int>(index));
                const bool open = ImGui::TreeNode("volume", "Volume %zu", index + 1);
                if (open) {
                    celestialChanged |= drawFogVolumeProperties(volume);
                    const bool remove = ImGui::Button("Remove volume");
                    ImGui::TreePop();
                    if (remove) {
                        fog.localVolumes.erase(fog.localVolumes.begin() + index);
                        celestialChanged = true;
                        ImGui::PopID();
                        break;
                    }
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
        ImGui::TreePop();
    }
    if (physicalAtmosphere && ImGui::TreeNode("Atmosphere")) {
        auto& atmosphere = celestialEnvironment.atmosphere;
        const auto editSpectrum = [&](const char* label, float3& value, float maximum) {
            float components[] = {value.x, value.y, value.z};
            if (ImGui::DragFloat3(label, components, 0.0001f, 0.0f, maximum,
                    "%.6f", ImGuiSliderFlags_AlwaysClamp)) {
                value = float3(components[0], components[1], components[2]);
                celestialChanged = true;
            }
        };
        celestialChanged |= ImGui::InputScalarN("Planet center (m)", ImGuiDataType_Double,
            atmosphere.planetCenter.data(), 3, nullptr, nullptr, "%.3f");
        celestialChanged |= ImGui::DragFloat("Ground radius (km)", &atmosphere.bottomRadiusKm,
            1.0f, 1.0f, 1e8f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Atmosphere top radius (km)", &atmosphere.topRadiusKm,
            1.0f, 1.0f, 1e8f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Rayleigh scale height (km)", &atmosphere.rayleighScaleHeightKm,
            0.1f, 0.001f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Mie scale height (km)", &atmosphere.mieScaleHeightKm,
            0.01f, 0.001f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::SliderFloat("Mie anisotropy", &atmosphere.mieAnisotropy, -0.99f, 0.99f, "%.3f");
        editSpectrum("Ground albedo", atmosphere.groundAlbedo, 1.0f);
        celestialChanged |= ImGui::DragFloat("Aerial perspective start depth (km)", &atmosphere.aerialPerspectiveStartDepthKm,
            0.001f, 0.0f, 1e6f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Aerial LUT range (km)", &atmosphere.maxAerialDistanceKm,
            1.0f, 0.001f, 1e6f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        if (ImGui::TreeNode("Spectral coefficients")) {
            ImGui::TextUnformatted("680, 550, 440 nm; coefficients in km^-1");
            editSpectrum("Rayleigh scattering", atmosphere.rayleighScattering, 1000.0f);
            editSpectrum("Mie scattering", atmosphere.mieScattering, 1000.0f);
            editSpectrum("Mie extinction", atmosphere.mieExtinction, 1000.0f);
            editSpectrum("Ozone absorption", atmosphere.ozoneAbsorption, 1000.0f);
            celestialChanged |= ImGui::DragFloat("Ozone center (km)", &atmosphere.ozoneCenterAltitudeKm,
                0.1f, 0.0f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            celestialChanged |= ImGui::DragFloat("Ozone half width (km)", &atmosphere.ozoneWidthKm,
                0.1f, 0.001f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::TreePop();
        }
        ImGui::TreePop();
    }
    if (celestialChanged) {
        applyWorldEnvironmentEdit(std::move(celestialEnvironment));
        if (appliedEnvironmentPreset != nullptr &&
            !renderGraphStatus_.starts_with("World environment edit rejected:")) {
            if (syncEnvironmentPresetExposure_) {
                auto lighting = scene_.lighting();
                lighting.exposureEV100 = appliedEnvironmentPreset->exposureEV100;
                lighting.autoExposure.compensation = appliedEnvironmentPreset->autoExposureCompensation;
                lighting.autoExposure.minEV100 = std::min(lighting.autoExposure.minEV100,
                    appliedEnvironmentPreset->autoExposureMinEV100);
                lighting.autoExposure.maxEV100 = std::max(lighting.autoExposure.maxEV100,
                    appliedEnvironmentPreset->autoExposureMaxEV100);
                lighting.autoExposure.histogramMinEV100 = std::min(lighting.autoExposure.histogramMinEV100,
                    lighting.autoExposure.minEV100);
                lighting.autoExposure.histogramMaxEV100 = std::max(lighting.autoExposure.histogramMaxEV100,
                    lighting.autoExposure.maxEV100);
                if (scene_.setLighting(lighting)) {
                    renderWorld_.setLighting(scene_.lighting());
                    sceneNonTransformDirty_ = true;
                    updateSceneDirtyState();
                    viewportPreviewNeedsRender_ = true;
                }
            }
            renderGraphStatus_ = std::string("Applied environment preset: ") + appliedEnvironmentPreset->label;
        }
    }
    if (renderGraphStatus_.starts_with("World environment edit rejected:")) {
        ImGui::TextWrapped("%s", renderGraphStatus_.c_str());
    }
    ImGui::EndDisabled();
    ImGui::PopID();

    if (!changed) {
        return;
    }
    beginEnvironmentEdit();
    renderWorld_.setEnvironment(environment);
    if (scene_.valid()) {
        if (scene_.setEnvironment(environment)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
        }
    }
    environmentUserEdited_ = true;
    environmentFromSample_ = false;
    preserveSampleEnvironmentForNextSceneLoad_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Updated scene environment";
}

bool EditorApplication::drawIESProfileControls(scene::PunctualLight& light)
{
    ImGui::PushID("IESProfile");
    ImGui::TextUnformatted("IES Profile");
    bool changed = false;
    if (ImGui::Button("Load .ies...")) {
        std::string error;
        const auto initialPath = light.iesProfile ? light.iesProfile->sourcePath : scene_.documentPath().parent_path();
        const auto path = openAssetFileDialog(window_, initialPath, AssetFilePurpose::IESProfile, error);
        if (!path.empty()) {
            if (auto profile = scene::loadIESProfile(path, error)) {
                light.iesProfile = std::move(profile);
                if (light.properties.type == "point" && length(light.direction) < 0.000001f) {
                    light.direction = float3(0.0f, -1.0f, 0.0f);
                }
                changed = true;
            }
        }
        if (!error.empty()) { sceneStatus_ = std::move(error); }
    }
    if (light.iesProfile) {
        ImGui::SameLine();
        if (ImGui::Button("Clear profile")) {
            light.iesProfile.reset();
            light.useIESIntensity = false;
            light.iesRollDegrees = 0.0f;
            changed = true;
        }
    }
    if (light.iesProfile) {
        const auto& path = light.iesProfile->sourcePath;
        const auto filename = path.filename().u8string();
        const auto sourcePath = path.u8string();
        ImGui::TextWrapped("%s", reinterpret_cast<const char*>(filename.c_str()));
        ImGui::SetItemTooltip("%s", reinterpret_cast<const char*>(sourcePath.c_str()));
        ImGui::Text("Measured peak: %.3g cd", light.iesProfile->peakCandela);
        changed |= ImGui::Checkbox("Use measured peak", &light.useIESIntensity);
        ImGui::SetItemTooltip("Use the peak candela from the IES file. The spot cone still limits the beam.");
        changed |= ImGui::DragFloat("Profile roll (deg)", &light.iesRollDegrees, 0.5f);
    }
    ImGui::PopID();
    return changed;
}

void EditorApplication::drawLightingControls()
{
    ImGui::TextUnformatted("Physical Lighting (metres)");
    ImGui::BeginDisabled(!scene_.valid());
    ImGui::PushID("WorldLighting");
    const auto& originalLighting = scene_.lighting();
    auto lighting = originalLighting;
    auto& exposure = lighting.autoExposure;
    const bool hasExposurePass = std::any_of(renderGraph_.nodes().begin(), renderGraph_.nodes().end(),
        [](const auto& node) { return node.type == "AutoExposurePass"; });
    ImGui::BeginDisabled(!hasExposurePass);
    bool changed = ImGui::Checkbox("Auto Exposure (Histogram)", &exposure.enabled);
    ImGui::EndDisabled();
    if (!hasExposurePass) { ImGui::TextDisabled("Add AutoExposurePass after HDR lighting to enable eye adaptation."); }
    ImGui::BeginDisabled(hasExposurePass && exposure.enabled);
    changed |= ImGui::DragFloat("Manual EV100", &lighting.exposureEV100,
        0.1f, -32.0f, 32.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!hasExposurePass);
    changed |= ImGui::DragFloat("Exposure Compensation (stops)", &exposure.compensation,
        0.1f, -16.0f, 16.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (exposure.enabled && ImGui::TreeNode("Eye Adaptation")) {
        changed |= ImGui::DragFloat("Min EV100", &exposure.minEV100,
            0.1f, -32.0f, exposure.maxEV100, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Max EV100", &exposure.maxEV100,
            0.1f, exposure.minEV100, 32.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Speed Up (stops/s)", &exposure.speedUp,
            0.1f, 0.0f, 64.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Speed Down (stops/s)", &exposure.speedDown,
            0.1f, 0.0f, 64.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Transition Distance (stops)", &exposure.transitionDistance,
            0.1f, 0.0f, 16.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Low Percent", &exposure.lowPercent,
            0.1f, 0.0f, exposure.highPercent - 0.1f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("High Percent", &exposure.highPercent,
            0.1f, exposure.lowPercent + 0.1f, 100.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Histogram Min EV100", &exposure.histogramMinEV100,
            0.1f, -32.0f, exposure.histogramMaxEV100 - 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Histogram Max EV100", &exposure.histogramMaxEV100,
            0.1f, exposure.histogramMinEV100 + 1.0f, 32.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::TreePop();
    }
    ImGui::EndDisabled();
    for (const char* type : {"point", "spot"}) {
        const std::string label = std::string("Add ") + type;
        if (ImGui::Button(label.c_str())) {
            scene::PunctualLight light;
            light.name = type;
            light.properties.type = type;
            light.properties.intensityUnit = scene::LightUnit::Candela;
            lighting.lights.push_back(std::move(light));
            changed = true;
        }
    }
    for (size_t i = 0; i < lighting.lights.size();) {
        auto& light = lighting.lights[i];
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::TreeNode("Light", "%s #%zu", light.name.c_str(), i + 1)) {
            changed |= drawPunctualLightProperties(light);
            changed |= drawIESProfileControls(light);
            const bool remove = ImGui::Button("Remove light");
            ImGui::TreePop();
            if (remove) {
                lighting.lights.erase(lighting.lights.begin() + static_cast<std::ptrdiff_t>(i));
                changed = true;
                ImGui::PopID();
                continue;
            }
        }
        ImGui::PopID();
        ++i;
    }
    if (ImGui::Button("Add rect light")) {
        lighting.rectLights.emplace_back();
        changed = true;
    }
    if (!lighting.rectLights.empty()) {
        ImGui::PushID("RectLights");
        for (size_t i = 0; i < lighting.rectLights.size();) {
            auto& light = lighting.rectLights[i];
            ImGui::PushID(static_cast<int>(i));
            bool remove = false;
            if (ImGui::TreeNode("RectLight", "%s #%zu", light.name.c_str(), i + 1)) {
                changed |= drawRectLightProperties(light);
                remove = ImGui::Button("Remove light");
                ImGui::TreePop();
            }
            ImGui::PopID();
            if (remove) {
                lighting.rectLights.erase(lighting.rectLights.begin() + static_cast<std::ptrdiff_t>(i));
                changed = true;
            } else {
                ++i;
            }
        }
        ImGui::PopID();
    }
    ImGui::PopID();
    ImGui::EndDisabled();
    const bool removedLight = lighting.lights.size() < originalLighting.lights.size() ||
        lighting.rectLights.size() < originalLighting.rectLights.size();
    if (changed && scene_.setLighting(lighting)) {
        if (removedLight) { discardRemovedWorldItemEdits(); }
        renderWorld_.setLighting(scene_.lighting());
        renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
        sceneNonTransformDirty_ = true;
        updateSceneDirtyState();
        viewportPreviewNeedsRender_ = true;
    }
}

void EditorApplication::drawWorldItemInspector(scene::WorldItemId item)
{
    const size_t index = *findWorldItemIndex(item);
    const auto name = scene_.worldItemName(item);
    if (name.empty()) { ImGui::TextUnformatted(worldItemTypeLabel(item.type)); }
    else { ImGui::TextUnformatted(name.data(), name.data() + name.size()); }
    ImGui::Separator();

    if (item.type == scene::WorldItemType::LocalFogVolume) {
        auto environment = scene_.worldEnvironment();
        if (!drawFogVolumeProperties(environment.volumetricFog.localVolumes[index])) { return; }
        if (!scene_.setWorldEnvironment(std::move(environment))) {
            sceneStatus_ = "Local fog volume edit rejected.";
            return;
        }
    } else {
        auto lighting = scene_.lighting();
        bool edited;
        if (item.type == scene::WorldItemType::PunctualLight) {
            auto& light = lighting.lights[index];
            edited = drawPunctualLightProperties(light);
            edited |= drawIESProfileControls(light);
        } else {
            edited = drawRectLightProperties(lighting.rectLights[index]);
        }
        if (!edited) { return; }
        if (!scene_.setLighting(std::move(lighting))) {
            sceneStatus_ = "Light edit rejected.";
            return;
        }
        renderWorld_.setLighting(scene_.lighting());
    }
    renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
    sceneNonTransformDirty_ = true;
    updateSceneDirtyState();
    viewportPreviewNeedsRender_ = true;
}

void EditorApplication::drawDecalControls()
{
    ImGui::PushID("SceneDecals");
    if (ImGui::Button("Add decal")) {
        scene::RenderDecal decal;
        decal.id = 1;
        while (std::ranges::find(scene_.decals(), decal.id, &scene::RenderDecal::id) != scene_.decals().end()) {
            ++decal.id;
        }
        auto position = scene_.bounds().center();
        if (const auto* selected = selectedSceneObject().tryGetComponent<scene::TransformComponent>()) {
            position = float3(selected->worldMatrix.a03, selected->worldMatrix.a13, selected->worldMatrix.a23);
        }
        decal.worldFromDecal.a03 = position.x;
        decal.worldFromDecal.a13 = position.y;
        decal.worldFromDecal.a23 = position.z;
        if (scene_.setDecal(decal)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
            notifyDecalsChanged();
        }
    }
    for (size_t i = 0; i < scene_.decals().size(); ++i) {
        const auto& decal = scene_.decals()[i];
        ImGui::PushID(static_cast<int>(decal.id));
        bool removed = false;
        if (ImGui::TreeNode("Projector", "Decal #%u", decal.id)) {
            removed = drawDecalInspector(decal);
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (removed) { break; }
    }
    ImGui::PopID();
}

bool EditorApplication::drawDecalInspector(scene::RenderDecal decal)
{
    const auto drawTexture = [&](const char* label, int32_t& index, std::filesystem::path& file) {
        const auto textureName = [&](int32_t slot) {
            return slot < 0 ? std::string("None") :
                "[" + std::to_string(slot) + "] " + scene_.textures()[slot].name;
        };
        bool selected = false;
        if (ImGui::BeginCombo(label, textureName(index).c_str())) {
            if (ImGui::Selectable("Load texture file...")) {
                std::string error;
                file = openAssetFileDialog(window_, scene_.documentPath().parent_path(), AssetFilePurpose::Decal, error);
                if (!error.empty()) { sceneStatus_ = std::move(error); }
                selected = !file.empty();
            }
            for (int32_t i = -1; i < static_cast<int32_t>(scene_.textures().size()); ++i) {
                if (ImGui::Selectable(textureName(i).c_str(), i == index)) {
                    index = i;
                    selected = true;
                }
            }
            ImGui::EndCombo();
        }
        return selected;
    };
    bool edited = ImGui::Checkbox("Enabled", &decal.enabled);
    float position[3], rotation[3], size[3];
    ImGuizmo::DecomposeMatrixToComponents(decal.worldFromDecal.a, position, rotation, size);
    if (ImGui::DragFloat3("Position (m)", position, 0.01f)) {
        decal.worldFromDecal.a03 = position[0];
        decal.worldFromDecal.a13 = position[1];
        decal.worldFromDecal.a23 = position[2];
        edited = true;
    }
    const bool shearedOrReflected = matrixHasShear(decal.worldFromDecal) || affineDeterminant(decal.worldFromDecal) < 0.0f;
    ImGui::BeginDisabled(shearedOrReflected);
    bool shapeChanged = ImGui::DragFloat3("Rotation (deg)", rotation, 0.25f);
    shapeChanged |= ImGui::DragFloat3("Size (m)", size, 0.01f, 0.0001f, 1e6f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    if (shearedOrReflected) { ImGui::TextDisabled("Rotation and size require an unreflected TRS transform."); }
    if (shapeChanged) {
        ImGuizmo::RecomposeMatrixFromComponents(position, rotation, size, decal.worldFromDecal.a);
        edited = true;
    }
    edited |= ImGui::InputInt("Priority", &decal.priority);
    edited |= ImGui::InputScalar("Receiver mask", ImGuiDataType_U32, &decal.receiverMask);
    edited |= ImGui::ColorEdit4("Color and opacity", decal.baseColor.a, ImGuiColorEditFlags_Float);
    std::filesystem::path colorFile, roughnessFile;
    edited |= drawTexture("Color texture", decal.baseColorTexture, colorFile);
    edited |= ImGui::SliderFloat("Roughness", &decal.roughness, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    edited |= ImGui::SliderFloat("Roughness opacity", &decal.roughnessOpacity, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    edited |= drawTexture("Roughness texture (R)", decal.roughnessTexture, roughnessFile);
    const bool remove = ImGui::Button("Remove decal");
    bool changed = false;
    if (remove) {
        if (gizmoWasUsing_) { finishViewportGizmoTransaction(); }
        changed = scene_.removeDecal(decal.id);
        if (changed) {
            if (sceneSelection_.decalId == decal.id) { sceneSelection_ = {}; }
            for (size_t i = transformCommands_.size(); i > 0; --i) {
                const auto* edit = std::get_if<DecalTransformEditValue>(&transformCommands_[i - 1].before);
                if (edit == nullptr || edit->id != decal.id) { continue; }
                transformCommands_.erase(transformCommands_.begin() + static_cast<ptrdiff_t>(i - 1));
                if (i <= transformCommandCursor_) { --transformCommandCursor_; }
                if (static_cast<int64_t>(i) <= savedTransformCommandCursor_) { --savedTransformCommandCursor_; }
            }
        }
    } else if (edited) {
        changed = scene_.setDecal(decal, colorFile, roughnessFile);
        if (!changed && (!colorFile.empty() || !roughnessFile.empty())) {
            sceneStatus_ = "Could not bind decal texture " + (colorFile.empty() ? roughnessFile : colorFile).string();
        }
    }
    if (changed) {
        sceneNonTransformDirty_ = true;
        updateSceneDirtyState();
        notifyDecalsChanged();
    }
    return remove && changed;
}

std::filesystem::path EditorApplication::browseShellFurTextureFile(const std::filesystem::path& currentPath)
{
    std::filesystem::path initialDir = currentPath;
    if (initialDir.empty()) {
        initialDir = !scene_.documentPath().empty()
            ? scene_.documentPath().parent_path()
            : scene_.sourcePath().parent_path();
    } else if (initialDir.is_relative()) {
        const std::filesystem::path baseDir = !scene_.documentPath().empty()
            ? scene_.documentPath().parent_path()
            : scene_.sourcePath().parent_path();
        if (!baseDir.empty()) {
            initialDir = (baseDir / initialDir).lexically_normal();
        }
    }
    std::string error;
    std::filesystem::path picked = openAssetFileDialog(window_, initialDir, AssetFilePurpose::ShellFurTexture, error);
    if (!error.empty()) {
        sceneStatus_ = std::move(error);
    }
    return picked;
}

void EditorApplication::beginEnvironmentEdit()
{
    if (environmentEditBaselineValid_) {
        return;
    }
    environmentEditBaseline_ = renderWorld_.environment();
    environmentEditBaselineValid_ = true;
    environmentEditBaselineUserEdited_ = environmentUserEdited_;
    environmentEditBaselineFromSample_ = environmentFromSample_;
}


void EditorApplication::drawSceneNode(scene::SceneEntity entity, std::span<const scene::SceneEntity> revealPath,
    const SceneGraphAttachmentMap& attachments)
{
    const auto& graph = scene_.sceneGraph();
    const auto object = graph.object(entity);
    const auto* sourceNode = object.tryGetComponent<scene::SourceNodeComponent>();
    const bool sourceMount = object.hasComponent<scene::SceneSourceComponent>();
    if (sourceNode == nullptr && !sourceMount) { return; }
    const auto* placement = scene_.terrainPlacementForObject(entity);
    if (placement && !placement->enabled) { return; }

    const auto& name = object.getComponent<scene::TagComponent>().name;
    const auto& relationship = object.getComponent<scene::RelationshipComponent>();
    const auto* mesh = object.tryGetComponent<scene::MeshComponent>();
    const std::string label = sourceMount || placement ? name : "[" + std::to_string(sourceNode->nodeIndex) + "] " + name;
    std::string tags;
    if (sourceMount) {
        tags = "Source ";
    } else if (placement) {
        tags = "Terrain Anchor ";
    }
    if (mesh != nullptr && mesh->meshIndex >= 0) {
        tags += "M";
        tags += std::to_string(mesh->meshIndex);
        tags += " ";
    }
    if (const auto* camera = object.tryGetComponent<scene::CameraComponent>(); camera != nullptr && camera->cameraIndex >= 0) {
        tags += "C";
        tags += std::to_string(camera->cameraIndex);
        tags += " ";
    }
    if (const auto* light = object.tryGetComponent<scene::LightComponent>(); light != nullptr && light->lightIndex >= 0) {
        tags += "L";
        tags += std::to_string(light->lightIndex);
        tags += " ";
    }
    if (!object.getComponent<scene::VisibilityComponent>().worldVisible) {
        tags += "hidden";
    }

    ImGui::TableNextRow();
    ImGui::TableNextColumn();

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth |
        (sourceMount ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_OpenOnArrow);
    const bool hasPrimitives = !placement && mesh != nullptr && !mesh->renderNodeIndices.empty();
    const auto attached = attachments.find(entity);
    const bool leaf = relationship.children.empty() && !hasPrimitives && attached == attachments.end();
    if (leaf) {
        flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    }
    if (sceneSelection_.object == entity && sceneSelection_.sceneLifetimeRevision == graph.lifetimeRevision() &&
        sceneSelection_.renderNodeIndex == scene::kInvalidSceneIndex) {
        flags |= ImGuiTreeNodeFlags_Selected;
    }

    const bool reveal = !revealPath.empty() && revealPath.back() == entity;
    if (reveal) { ImGui::SetNextItemOpen(true); }
    const bool probeRow = gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreeProbe == entity &&
        gizmoSmokeInput_->sceneTreePrimitiveProbe == scene::kInvalidSceneIndex &&
        !gizmoSmokeInput_->sceneTreeDecalProbe && !gizmoSmokeInput_->sceneTreeWorldItemProbe;
    if (probeRow) { gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth; }
    const bool open = ImGui::TreeNodeEx(
        reinterpret_cast<void*>(static_cast<intptr_t>(entity)),
        flags,
        "%s",
        label.c_str());
    if (probeRow) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (sourceNode != nullptr && ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::Node,
            .object = entity,
            .sceneLifetimeRevision = graph.lifetimeRevision(),
            .index = sourceNode->nodeIndex,
            .nodeIndex = sourceNode->nodeIndex,
            .meshIndex = mesh != nullptr ? mesh->meshIndex : scene::kInvalidSceneIndex,
        };
    }
    if (ImGui::IsItemHovered()) {
        const auto& world = object.getComponent<scene::TransformComponent>().worldMatrix;
        const float3 translation(world.a03, world.a13, world.a23);
        const char* parentName = relationship.parent != scene::kNullSceneEntity
            ? graph.object(relationship.parent).getComponent<scene::TagComponent>().name.c_str()
            : "Scene";
        ImGui::SetTooltip(
            "Parent: %s\nWorld translation: %s",
            parentName,
            scene::formatVec3(translation).c_str());
    }
    ImGui::TableNextColumn();
    if (tags.empty()) {
        ImGui::TextDisabled("-");
    } else {
        ImGui::TextUnformatted(tags.c_str());
    }

    if (open && !leaf) {
        const auto childRevealPath = reveal ? revealPath.first(revealPath.size() - 1) : std::span<const scene::SceneEntity>{};
        if (hasPrimitives) {
            for (const int32_t renderNodeIndex : mesh->renderNodeIndices) {
                drawScenePrimitive(renderNodeIndex);
            }
        }
        for (const scene::SceneEntity child : relationship.children) {
            drawSceneNode(child, childRevealPath, attachments);
        }
        if (attached != attachments.end()) {
            for (const auto* decal : attached->second.decals) { drawSceneDecal(*decal); }
            for (const auto* fur : attached->second.shellFurs) { drawSceneShellFur(*fur); }
            for (const auto item : attached->second.worldItems) { drawSceneWorldItem(item); }
        }
        ImGui::TreePop();
    }
}

void EditorApplication::drawScenePrimitive(int32_t renderNodeIndex)
{
    const auto& instance = scene_.renderNodes()[renderNodeIndex];
    const auto& primitive = scene_.renderPrimitives()[instance.renderPrimitiveIndex];
    const std::string label = "Primitive " + std::to_string(primitive.primitiveIndex);
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    ImGui::PushID(renderNodeIndex);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const bool selected = sceneSelection_.sceneLifetimeRevision == lifetime &&
        sceneSelection_.renderNodeIndex == renderNodeIndex;
    const auto flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth | (selected ? ImGuiTreeNodeFlags_Selected : 0);
    ImGui::TreeNodeEx("PrimitiveInstance", flags, "%s", label.c_str());
    if (gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreePrimitiveProbe == renderNodeIndex) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth;
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (ImGui::IsItemClicked()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::RenderPrimitive,
            .object = instance.object,
            .sceneLifetimeRevision = lifetime,
            .index = instance.renderPrimitiveIndex,
            .nodeIndex = instance.nodeIndex,
            .meshIndex = primitive.meshIndex,
            .primitiveIndex = primitive.primitiveIndex,
            .renderNodeIndex = renderNodeIndex,
        };
        gizmoOperation_ = GizmoOperation::Translate;
    }
    ImGui::SetItemTooltip("%s", primitive.name.c_str());
    ImGui::TableNextColumn();
    if (instance.materialIndex >= 0) {
        const auto& material = scene_.materials()[instance.materialIndex].name;
        ImGui::TextUnformatted(material.c_str());
        ImGui::SetItemTooltip("%s", material.c_str());
    }
    ImGui::PopID();
}

void EditorApplication::drawSceneDecal(const scene::RenderDecal& decal)
{
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    const auto name = scene_.decalName(decal.id);
    const auto label = name.empty() ? "Decal #" + std::to_string(decal.id) : std::string(name);
    const bool selected = sceneSelection_.sceneLifetimeRevision == lifetime && sceneSelection_.decalId == decal.id;
    const auto flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth | (selected ? ImGuiTreeNodeFlags_Selected : 0);
    ImGui::PushID("SceneDecal");
    ImGui::PushID(static_cast<int>(decal.id));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TreeNodeEx("Projector", flags, "%s", label.c_str());
    if (gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreeDecalProbe == decal.id) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth;
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (ImGui::IsItemClicked()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::Decal,
            .sceneLifetimeRevision = lifetime,
            .decalId = decal.id,
        };
        gizmoOperation_ = GizmoOperation::Translate;
    }
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(decal.enabled ? "Decal" : "Decal (disabled)");
    ImGui::PopID();
    ImGui::PopID();
}

void EditorApplication::drawSceneWorldItem(scene::WorldItemId item)
{
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    const auto name = scene_.worldItemName(item);
    const char* tag = worldItemTypeLabel(item.type);
    const auto label = name.empty() ? std::string(tag) + " " + std::to_string(*findWorldItemIndex(item) + 1) : std::string(name);
    const bool selected = sceneSelection_.sceneLifetimeRevision == lifetime && sceneSelection_.worldItem == item;
    const auto flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth | (selected ? ImGuiTreeNodeFlags_Selected : 0);
    ImGui::PushID(tag);
    ImGui::PushID(reinterpret_cast<const void*>(static_cast<uintptr_t>(item.id)));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TreeNodeEx("WorldItem", flags, "%s", label.c_str());
    if (gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreeWorldItemProbe == item) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth;
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (ImGui::IsItemClicked()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::WorldItem,
            .sceneLifetimeRevision = lifetime,
            .worldItem = item,
        };
        gizmoOperation_ = GizmoOperation::Translate;
    }
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(tag);
    ImGui::PopID();
    ImGui::PopID();
}


} // namespace metallic
