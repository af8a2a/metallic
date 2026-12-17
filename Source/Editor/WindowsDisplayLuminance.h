#pragma once

#include "Runtime/Render/Core/DisplayOutput.h"
#include "Runtime/Render/GAPI/RHIResult.h"

struct SDL_Window;

namespace metallic::editor_app_detail {

[[nodiscard]] render::Result<render::DisplayLuminanceCapabilities> windowsDisplayLuminance(SDL_Window* window);

} // namespace metallic::editor_app_detail
