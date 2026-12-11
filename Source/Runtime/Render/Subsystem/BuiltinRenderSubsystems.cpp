#include "Runtime/Render/Subsystem/BuiltinRenderSubsystems.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/ShellFurSubsystem.h"
#include "Runtime/Render/Subsystem/TerrainVirtualTextureSubsystem.h"

#include <array>

namespace metallic::render {

bool registerBuiltInRenderSubsystems(RenderSubsystemHost& host, std::string& log)
{
    if (!host.isRegistered(StreamerSubsystem::kSubsystemId) &&
        !host.registerSubsystem<StreamerSubsystem>(log)) {
        return false;
    }
    constexpr std::array dependencies{StreamerSubsystem::kSubsystemId};
    if (!host.isRegistered(GPUSceneSubsystem::kSubsystemId) &&
        !host.registerSubsystem<GPUSceneSubsystem>(dependencies, log)) {
        return false;
    }
    if (!host.isRegistered(EnvironmentLightingSubsystem::kSubsystemId) &&
        !host.registerSubsystem<EnvironmentLightingSubsystem>(dependencies, log)) {
        return false;
    }
    if (!host.isRegistered(GroomSubsystem::kSubsystemId) &&
        !host.registerSubsystem<GroomSubsystem>(log)) {
        return false;
    }
    constexpr std::array rigDependencies{StreamerSubsystem::kSubsystemId, GPUSceneSubsystem::kSubsystemId};
    if (!host.isRegistered(CharacterRigSubsystem::kSubsystemId) &&
        !host.registerSubsystem<CharacterRigSubsystem>(rigDependencies, log)) {
        return false;
    }
    if (!host.isRegistered(ShellFurSubsystem::kSubsystemId) &&
        !host.registerSubsystem<ShellFurSubsystem>(log)) {
        return false;
    }
    return host.isRegistered(TerrainVirtualTextureSubsystem::kSubsystemId) ||
        host.registerSubsystem<TerrainVirtualTextureSubsystem>(log);
}

} // namespace metallic::render
