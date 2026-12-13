#pragma once

#include "Runtime/Debug/DebugCore.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stop_token>

namespace metallic::debug {

// The pipe has a single reader. Hand a control request to the render owner
// without holding the debug core lock or accessing scene state on the IO thread.
class DebugFrameControl {
public:
    using Clock = std::chrono::steady_clock;
    DebugValue dispatch(DebugCore& core, const DebugValue& request, std::stop_token stop, Clock::time_point deadline)
    {
        static const DebugValue methods = {"playback.state", "playback.pause", "playback.resume", "playback.step",
            "settings.list", "settings.get", "settings.set", "camera.get", "camera.set", "history.reset",
            "transaction.begin", "transaction.rollback", "transaction.commit"};
        if (!request.is_object() || !request.contains("method") ||
            std::find(methods.begin(), methods.end(), request["method"]) == methods.end()) {
            auto response = core.dispatch(request);
            if (response.at("status") == "ok" && request.at("method") == "hello") {
                auto& advertised = response["result"]["methods"];
                for (const auto& method : methods) { advertised.push_back(method); }
                response["result"]["control"] = {{"boundary", "before-render"}, {"sessionRequired", true}};
            }
            return response;
        }
        const auto id = request.value("id", DebugValue(nullptr));
        if (request.value("version", DebugValue(1)) != 1) {
            return debugErrorResponse(id, "ProtocolError", "Expected version 1 request");
        }
        if (!request.contains("session") || request.at("session") != core.session()) {
            return debugErrorResponse(id, "StaleSession", "Frame control requires the current session");
        }
        std::unique_lock lock(mutex_);
        deadline_ = deadline - std::chrono::milliseconds(200);
        pending_ = request;
        signal_.notify_all();
        if (!signal_.wait_until(lock, stop, deadline_, [&] { return pending_.is_null(); })) {
            pending_ = nullptr; // A timeout cannot turn into a delayed setting change.
            return debugErrorResponse(id, "Timeout", "No frame boundary available");
        }
        return std::move(response_);
    }

    template<class Handler>
    bool service(Handler&& handler, std::chrono::milliseconds wait = {})
    {
        std::unique_lock lock(mutex_);
        if (pending_.is_null() && (wait.count() == 0 || !signal_.wait_for(lock, wait, [&] { return !pending_.is_null(); }))) {
            return false;
        }
        const auto id = pending_.value("id", DebugValue(nullptr));
        try {
            if (Clock::now() >= deadline_) { throw DebugError{"Timeout", "Frame boundary missed"}; }
            auto result = handler(pending_.at("method").get<std::string>(), pending_.value("params", DebugValue::object()));
            response_ = {{"version", 1}, {"id", id}, {"status", "ok"}, {"result", std::move(result)}};
        } catch (const DebugError& error) {
            response_ = debugErrorResponse(id, error.code, error.message);
        } catch (const std::exception& error) {
            response_ = debugErrorResponse(id, "InvalidArgument", error.what());
        }
        pending_ = nullptr;
        signal_.notify_all();
        return true;
    }

private:
    std::mutex mutex_;
    std::condition_variable_any signal_;
    DebugValue pending_, response_;
    Clock::time_point deadline_;
};

} // namespace metallic::debug
