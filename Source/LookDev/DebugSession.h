#pragma once

#include "DebugBundle.h"
#include "Runtime/Render/Debug/RenderControls.h"

namespace metallic::lookdev {

class DebugSession {
public:
    DebugSession(DebugCase& plan, DebugBundle& bundle, render::RenderGraph& graph, render::RenderView& view,
        render::RenderGraphPreviewRenderer& preview, const scene::SceneDocument& document, bool interactive) :
        plan_(plan), bundle_(bundle),
        controls_(graph, view, render::control::LightingControls{document.lighting(), document.worldEnvironment(),
            [&preview](const auto& value) { return preview.setLighting(value); },
            [&preview](const auto& value) { return preview.setWorldEnvironment(value); }})
    {
        controls_.frameLimit = plan.count;
        controls_.paused = plan.startPaused;
        if (plan.spec.contains("settings")) {
            for (const auto& [key, value] : plan.spec.at("settings").items()) {
                controls_.command("settings.set", {{"key", key}, {"value", value}});
            }
        }
        bundle_.storeSettings(controls_.settings());
        if (plan.spec.contains("events")) {
            for (auto event : plan.spec.at("events")) {
                const uint32_t frame = event.at("frame");
                const auto op = caseString(event.at("op"), "op");
                requireCase(op == "settings.set" || op == "camera.set" || op == "history.reset" ||
                    op == "transaction.begin" || op == "transaction.commit" || op == "transaction.rollback",
                    "Unknown case event " + op);
                event.erase("op");
                event.erase("frame");
                events_[frame].emplace_back(op, std::move(event));
            }
        }
        if (interactive) {
            mailbox_ = std::make_shared<debug::DebugFrameControl>();
            auto& runtime = bundle_.runtime();
            runtime.core().setEngineState({{"state", "Warmup"}});
            if (auto started = runtime.start(mailbox_); !started) { throw started.error(); }
            std::puts(Json{{"event", "LookDevDebugControl"}, {"session", runtime.core().session()}}.dump().c_str());
            std::fflush(stdout);
        }
    }

    void beforeRender(uint32_t index, Json& changes)
    {
        if (!plan_.keys.empty() || plan_.spec.at("orbitDegrees") != 0) { controls_.trackAdvanced(); }
        const auto found = events_.find(index);
        if (found != events_.end()) {
            for (const auto& [op, args] : found->second) { controls_.command(op, args, &changes); }
        }
        if (!mailbox_) { return; }
        using namespace std::chrono_literals;
        auto& runtime = bundle_.runtime();
        do {
            runtime.poll();
            runtime.core().setEngineState({{"state", controls_.waiting() ? "Paused" : "Running"}, {"frame", index}});
            const bool handled = mailbox_->service([&](const auto& op, const auto& args) {
                auto result = controls_.command(op, args, &changes);
                return result;
            }, controls_.waiting() ? 300s : 0s);
            if (!handled && controls_.waiting()) { throw debug::DebugError{"Timeout", "Paused for five minutes without a control command"}; }
        } while (controls_.waiting());
        const size_t scripted = found == events_.end() ? 0 : found->second.size();
        for (size_t i = scripted; i < changes.size(); ++i) { plan_.spec["events"].push_back(changes[i]); }
    }
    void rendered() { controls_.rendered(); }

private:
    DebugCase& plan_;
    DebugBundle& bundle_;
    render::control::RenderControls controls_;
    std::map<uint32_t, std::vector<std::pair<std::string, Json>>> events_;
    std::shared_ptr<debug::DebugFrameControl> mailbox_;
};

} // namespace metallic::lookdev
