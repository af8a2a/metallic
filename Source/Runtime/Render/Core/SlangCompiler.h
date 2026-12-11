#pragma once

// Runtime consumers receive lightweight RHI vocabulary types here; include
// Runtime/Render/GAPI/RHI.h directly when invoking Device/CommandBuffer APIs.
// Shader codegen sources include SlangCompilerApi.h directly; see its header.
#include "Runtime/Render/GAPI/RHITypes.h"
#include "Runtime/Render/Core/SlangCompilerApi.h"
