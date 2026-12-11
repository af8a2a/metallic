#include "Editor/EditorApplication.h"

#include "imgui.h"

#include <algorithm>

namespace metallic {
namespace {

constexpr double kWatchRefreshSeconds = 0.5;

std::string queryWatchJobStatus(debug::DebugCore& core, const std::string& job)
{
    if (job.empty()) { return "No job associated with this watch."; }
    const auto response = core.dispatch({{"method", "jobs.get"}, {"params", {{"job", job}}}});
    if (response.at("status") != "ok") {
        return "Job not available (" + response.at("error").at("code").get<std::string>() + ")";
    }
    const auto& result = response.at("result");
    auto state = result.at("state").get<std::string>();
    if (const auto error = result.find("error"); error != result.end()) {
        state += " (" + error->at("code").get<std::string>() + ")";
    }
    return state;
}

} // namespace

void EditorApplication::drawDebugControlPanel()
{
    if (!debugControlOpen_) { return; }
    ImGui::SetNextWindowSize(ImVec2(480.0f * mainScale_, 300.0f * mainScale_), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Debug Control", &debugControlOpen_)) {
        ImGui::End();
        return;
    }
    if (!debugRuntime_) {
        ImGui::TextUnformatted("Debug control is off.");
        ImGui::TextWrapped("Restart Metallic with --debug-control to inspect watches.");
        ImGui::End();
        return;
    }

    auto& core = debugRuntime_->core();
    const bool refresh = debugControlWatchList_.is_null() || ImGui::IsWindowAppearing() ||
        ImGui::GetTime() >= debugControlNextRefresh_;
    if (refresh) {
        debugControlWatchList_ = core.dispatch({{"method", "watch.list"}});
        debugControlNextRefresh_ = ImGui::GetTime() + kWatchRefreshSeconds;
    }
    if (debugControlWatchList_.at("status") != "ok") {
        ImGui::TextWrapped("Could not list watches: %s",
            debugControlWatchList_.at("error").at("message").get_ref<const std::string&>().c_str());
        ImGui::End();
        return;
    }

    const auto& watches = debugControlWatchList_.at("result");
    if (watches.empty()) {
        ImGui::TextUnformatted("No watches in this session.");
        ImGui::TextWrapped("Create a watch with metallicctl to see it here.");
    }
    bool changedSelection = false;
    if (!watches.empty() && ImGui::BeginTable("Watches", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) {
        ImGui::TableSetupColumn("Watch");
        ImGui::TableSetupColumn("State");
        ImGui::TableSetupColumn("Samples");
        ImGui::TableSetupColumn("Cadence");
        ImGui::TableHeadersRow();
        for (const auto& watch : watches) {
            const auto& id = watch.at("watch").get_ref<const std::string&>();
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (ImGui::Selectable(id.c_str(), id == debugControlSelectedWatch_, ImGuiSelectableFlags_SpanAllColumns)) {
                changedSelection = id != debugControlSelectedWatch_;
                debugControlSelectedWatch_ = id;
            }
            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(watch.at("state").get_ref<const std::string&>().c_str());
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%u / %u", watch.at("samples").get<unsigned>(), watch.at("maxSamples").get<unsigned>());
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("Every %u exec.", watch.at("everyExecutions").get<unsigned>());
        }
        ImGui::EndTable();
    }

    const auto selected = std::find_if(watches.begin(), watches.end(), [&](const auto& watch) {
        return watch.at("watch") == debugControlSelectedWatch_;
    });
    if (selected == watches.end()) {
        debugControlSelectedWatch_.clear();
        debugControlJobStatus_.clear();
    } else {
        const auto& job = selected->at("job").get_ref<const std::string&>();
        if (refresh || changedSelection) { debugControlJobStatus_ = queryWatchJobStatus(core, job); }
        ImGui::Separator();
        if (job.empty()) {
            ImGui::TextUnformatted(debugControlJobStatus_.c_str());
        } else {
            ImGui::Text("Job %s: %s", job.c_str(), debugControlJobStatus_.c_str());
        }
        const auto& result = selected->at("result");
        if (const auto reason = result.find("reason"); reason != result.end()) {
            ImGui::TextWrapped("Watch ended: %s", reason->get_ref<const std::string&>().c_str());
        }
    }
    ImGui::End();
}

} // namespace metallic
