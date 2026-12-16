#pragma once

#include "Runtime/Debug/DebugFrameControl.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Debug/DebugArguments.h"
#include "Runtime/Render/RenderGraph/RenderGraphNode.h"
#include "Runtime/Scene/SceneLighting.h"

#include <functional>
#include <optional>
#include <set>

namespace metallic::render::control {

using Setting = RenderGraphRuntimeSetting;
using Type = RenderGraphRuntimeSettingType;

inline const Json* atPath(const Json& object, std::string_view path)
{
    const auto* item = &object;
    while (true) {
        const size_t dot = path.find('.');
        const auto field = item->find(std::string(path.substr(0, dot)));
        if (field == item->end()) { return nullptr; }
        item = &*field;
        if (dot == path.npos) { return item; }
        path.remove_prefix(dot + 1);
    }
}

inline Json describeSetting(const Setting& setting, const Json& value)
{
    static constexpr const char* names[] = {"bool", "int", "float", "float3", "color4", "enum", "action", "float4", "string"};
    Json options = Json::array();
    for (const auto& option : setting.options) { options.push_back({{"label", option.label}, {"value", option.value}}); }
    return {{"type", names[static_cast<size_t>(setting.type)]}, {"label", setting.label}, {"value", value},
        {"default", setting.defaultValue}, {"min", setting.minValue}, {"max", setting.maxValue}, {"options", options},
        {"writable", setting.type != Type::ActionCounter && setting.type != Type::String},
        {"invalidateHistory", setting.invalidateHistory}, {"rebuildGraph", setting.rebuildGraph}};
}

inline void validateSetting(const Setting& setting, const Json& value)
{
    const std::string error = "Invalid value for " + setting.key;
    const auto number = [&](const Json& component, size_t index) {
        const double scalar = caseNumber(component, setting.key);
        const auto& lo = setting.minValue.is_array() ? setting.minValue.at(index) : setting.minValue;
        const auto& hi = setting.maxValue.is_array() ? setting.maxValue.at(index) : setting.maxValue;
        requireCase(std::abs(scalar) <= std::numeric_limits<float>::max() &&
            (!lo.is_number() || scalar >= lo.get<double>()) && (!hi.is_number() || scalar <= hi.get<double>()), error);
    };
    switch (setting.type) {
    case Type::Bool: requireCase(value.is_boolean(), error); break;
    case Type::Int:
        requireCase(value.is_number_integer() && value >= INT32_MIN && value <= UINT32_MAX, error);
        number(value, 0);
        break;
    case Type::Float: number(value, 0); break;
    case Type::Float3:
    case Type::Float4:
    case Type::Color4:
        requireCase(value.is_array() && value.size() == (setting.type == Type::Float3 ? 3 : 4), error);
        for (size_t i = 0; i < value.size(); ++i) { number(value[i], i); }
        break;
    case Type::Enum:
        requireCase(std::any_of(setting.options.begin(), setting.options.end(), [&](const auto& option) {
            return option.value == value && option.value.is_number_integer() == value.is_number_integer();
        }), error);
        break;
    default: throw debug::DebugError{"ReadOnly", setting.key + " is not remotely writable"};
    }
}

// The preview owns temporary lighting overrides. The interactive editor only
// exposes runtime pass settings and its view, never edits the saved document.
struct LightingControls {
    scene::LightingSettings lighting;
    environment::WorldEnvironment world;
    std::function<bool(const scene::LightingSettings&)> setLighting;
    std::function<bool(const environment::WorldEnvironment&)> setWorld;
};

class RenderControls {
public:
    RenderControls(RenderGraph& graph, RenderView& view, std::optional<LightingControls> lighting = {}) :
        graph_(graph), view_(view), lights_(std::move(lighting)) {}

    Json settings(const std::string& prefix = {}, const std::string& key = {}, const Json* replacement = nullptr)
    {
        Json entries = Json::object();
        const auto selected = [&](const std::string& name) {
            return name.starts_with(prefix) && (key.empty() || key == name);
        };
        for (const auto& node : graph_.nodes()) {
            const auto root = node.name + ".";
            if ((!key.empty() && !key.starts_with(root)) || (!root.starts_with(prefix) && !prefix.starts_with(root))) { continue; }
            auto pass = createRenderGraphPass(node.type);
            if (!pass) { throw debug::DebugError{"Unsupported", "Unregistered pass type " + node.type}; }
            auto properties = node.properties;
            properties.update(node.runtimeProperties, true);
            pass->setProperties(properties);
            for (const auto& setting : pass->runtimeSettings()) {
                const std::string name = root + setting.key;
                if (!selected(name) || setting.key.starts_with("camera.")) { continue; }
                const auto* property = atPath(properties, setting.key);
                const auto& original = property ? *property : setting.defaultValue;
                if (replacement) {
                    validateSetting(setting, *replacement);
                    if (original != *replacement) {
                        if (!graph_.setNodeRuntimeProperty(node.id, setting.key, *replacement)) {
                            throw debug::DebugError{"InvalidState", "Could not update runtime property " + name};
                        }
                        if (snapshot_) { snapshot_->editedNodes.insert(node.id); }
                        if (setting.invalidateHistory || setting.rebuildGraph) { graph_.markDirty(); }
                    }
                }
                entries[name] = describeSetting(setting, replacement ? *replacement : original);
                if (replacement) { return entries; }
            }
        }
        if (lights_ && (key.empty() || key.starts_with("lighting."))) {
            auto edit = [&](std::string name, Type type, Json value, Json lo = {}, Json hi = {}) {
                if (!selected(name)) { return false; }
                const Setting desc{.key = name, .label = name, .type = type, .defaultValue = nullptr,
                    .minValue = lo, .maxValue = hi, .invalidateHistory = true};
                if (replacement) { validateSetting(desc, *replacement); }
                entries[name] = describeSetting(desc, replacement ? *replacement : value);
                return replacement && value != *replacement;
            };
            auto lighting = lights_->lighting;
            auto& exposure = lighting.autoExposure;
            bool changed = false;
            if (edit("lighting.exposureEV100", Type::Float, lighting.exposureEV100, -32, 32)) {
                lighting.exposureEV100 = *replacement; changed = true;
            }
            if (edit("lighting.autoExposure.enabled", Type::Bool, exposure.enabled)) {
                exposure.enabled = *replacement; changed = true;
            }
            if (edit("lighting.autoExposure.compensation", Type::Float, exposure.compensation, -16, 16)) {
                exposure.compensation = *replacement; changed = true;
            }
            for (size_t i = 0; i < lighting.lights.size(); ++i) {
                auto& light = lighting.lights[i];
                const auto root = "lighting.lights." + std::to_string(i);
                if (edit(root + ".enabled", Type::Bool, light.enabled)) { light.enabled = *replacement; changed = true; }
                if (edit(root + ".intensity", Type::Float, light.properties.intensity, 0)) {
                    light.properties.intensity = *replacement; changed = true;
                }
            }
            if (changed) {
                requireCase(scene::validLightingSettings(lighting) && lights_->setLighting(lighting), "Invalid light settings");
                lights_->lighting = std::move(lighting);
                if (snapshot_) { snapshot_->editedLights = true; }
            }
            auto world = lights_->world;
            auto& sun = world.sun;
            if (edit("lighting.sun.enabled", Type::Bool, sun.enabled)) { sun.enabled = *replacement; }
            if (edit("lighting.sun.illuminance", Type::Float, sun.illuminance, 0, 1e12)) { sun.illuminance = *replacement; }
            if (edit("lighting.sun.color", Type::Float3, {sun.color.x, sun.color.y, sun.color.z},
                    Json::array({0.0, 0.0, 0.0}), Json::array({1e6, 1e6, 1e6}))) {
                sun.color = float3(replacement->at(0).get<float>(), replacement->at(1).get<float>(), replacement->at(2).get<float>());
            }
            if (selected("lighting.sun.irradianceMode")) {
                const Setting desc{.key = "lighting.sun.irradianceMode", .label = "lighting.sun.irradianceMode",
                    .type = Type::Enum, .defaultValue = "spectral",
                    .options = {{"Spectral TOA", "spectral"}, {"Photometric (Lux + Color)", "photometric"}},
                    .invalidateHistory = true};
                const Json current = environment::celestialIrradianceModeName(sun.irradianceMode);
                if (replacement) { validateSetting(desc, *replacement); }
                entries[desc.key] = describeSetting(desc, replacement ? *replacement : current);
                if (replacement && current != *replacement) {
                    environment::parseCelestialIrradianceMode(replacement->get<std::string>(), sun.irradianceMode);
                }
            }
            if (edit("lighting.sun.direction", Type::Float3, {sun.direction.x, sun.direction.y, sun.direction.z})) {
                sun.direction = float3(replacement->at(0).get<float>(), replacement->at(1).get<float>(), replacement->at(2).get<float>());
            }
            if (world != lights_->world) {
                requireCase(environment::validWorldEnvironment(world) && lights_->setWorld(world), "Invalid world environment");
                lights_->world = std::move(world);
            }
        }
        if (!key.empty() && entries.empty()) { throw debug::DebugError{"NotFound", "Unknown runtime setting " + key}; }
        return entries;
    }

    Json state() const
    {
        return {{"nextFrame", nextFrame}, {"paused", paused}, {"stepsRemaining", steps}, {"transaction", snapshot_.has_value()},
            {"revision", revision_}, {"graphDirty", graph_.dirty()}, {"cutSerial", view_.cutSerial()}};
    }

    bool waiting() const { return paused && steps == 0; }
    void rendered() { if (steps) { --steps; } ++nextFrame; }
    // A track owns the base pose for this frame. A transaction may restore an
    // explicit override, but must never rewind a moving camera to its begin frame.
    void trackAdvanced() { if (snapshot_) { snapshot_->editedCamera = false; } }
    uint64_t nextFrame = 0;
    std::optional<uint64_t> frameLimit;
    uint32_t steps = 0;
    bool paused = false;

    // Script and pipe calls share validation. Only successful state changes
    // are journalled, so the journal can be replayed without a pipe.
    Json command(const std::string& op, const Json& args, Json* journal = nullptr)
    {
        if (op == "settings.list") {
            checkFields(args, {"prefix"}, op);
            return settings(args.value("prefix", ""));
        }
        if (op == "settings.get") {
            checkFields(args, {"key"}, op);
            const auto key = caseString(args.at("key"), "key");
            return settings({}, key).at(key);
        }
        if (op == "camera.get") { checkFields(args, {}, op); return view_.cameraProperties(); }
        if (op.starts_with("playback.")) {
            if (op == "playback.step") {
                checkFields(args, {"count"}, op);
                const auto count = caseCount(args.value("count", Json(1)), 1, 1000000, "step count");
                requireCase(waiting() && (!frameLimit || nextFrame + count <= *frameLimit), "Step requires paused playback and enough frames");
                steps = count;
            } else {
                checkFields(args, {}, op);
                if (op == "playback.pause") { paused = true; steps = 0; }
                else if (op == "playback.resume") { paused = false; steps = 0; }
                else { requireCase(op == "playback.state", "Unknown playback operation"); }
            }
            return state();
        }
        Json receipt = Json::object();
        if (op == "settings.set") {
            checkFields(args, {"key", "value"}, op);
            const auto key = caseString(args.at("key"), "key");
            receipt["setting"] = settings({}, key, &args.at("value")).at(key);
        } else if (op == "camera.set") {
            checkFields(args, {"camera", "cut"}, op);
            const bool cut = args.value("cut", true);
            const auto camera = caseCamera(args.at("camera"), view_.camera());
            if (snapshot_ && !snapshot_->editedCamera) {
                snapshot_->camera = view_.camera();
                snapshot_->editedCamera = true;
            }
            requireCase(view_.setCamera(camera), "Invalid view");
            if (cut) { resetHistory(); }
            receipt["camera"] = view_.cameraProperties();
        } else {
            checkFields(args, {}, op);
            if (op == "history.reset") { resetHistory(); }
            else if (op == "transaction.begin") {
                requireCase(!snapshot_, "A transaction is already open");
                snapshot_ = Snapshot{graph_, view_.camera(), lights_};
            } else if (op == "transaction.commit" || op == "transaction.rollback") {
                requireCase(snapshot_.has_value(), "No active transaction");
                if (op == "transaction.rollback") { rollback(); }
                snapshot_.reset();
            } else { throw debug::DebugError{"Unsupported", "Unknown control operation " + op}; }
        }
        ++revision_;
        if (journal) {
            Json event = args;
            event.update({{"op", op}, {"frame", nextFrame}});
            journal->push_back(std::move(event));
        }
        receipt["state"] = state();
        return receipt;
    }

private:
    struct Snapshot {
        RenderGraph graph;
        ViewCamera camera;
        std::optional<LightingControls> lights;
        std::set<uint32_t> editedNodes;
        bool editedCamera = false;
        bool editedLights = false;
    };
    void resetHistory()
    {
        view_.cameraCut();
        // A compile also invalidates graph-owned history and pass-private accumulation.
        graph_.markDirty();
    }
    void rollback()
    {
        const auto& original = snapshot_->graph;
        requireCase(graph_.name() == original.name() && graph_.nodes().size() == original.nodes().size(), "Graph changed during transaction");
        for (const auto& node : original.nodes()) {
            const auto* current = graph_.findNode(node.id);
            requireCase(current && current->name == node.name && current->type == node.type, "Pass changed during transaction");
        }
        for (const auto& node : original.nodes()) {
            if (snapshot_->editedNodes.contains(node.id)) { graph_.setNodeRuntimeProperties(node.id, node.runtimeProperties); }
        }
        if (snapshot_->editedCamera) { view_.setCamera(snapshot_->camera); }
        if (lights_) {
            const auto& previous = *snapshot_->lights;
            if (snapshot_->editedLights) { requireCase(lights_->setLighting(previous.lighting), "Could not restore lights"); }
            if (previous.world != lights_->world) { requireCase(lights_->setWorld(previous.world), "Could not restore sun"); }
            lights_ = previous;
        }
        resetHistory();
    }
    RenderGraph& graph_;
    RenderView& view_;
    std::optional<LightingControls> lights_;
    std::optional<Snapshot> snapshot_;
    uint64_t revision_ = 0;
};

} // namespace metallic::render::control
