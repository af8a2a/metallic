#language slang 2026
module VsmDepthFragment;

import ShaderCore;
import Material;
import MaterialProgram;
import VirtualShadowMapGeometry;
import VirtualShadowMapCommon;

#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapProjectionGrid.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapPhysicalPoolInterop.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapBatchInterop.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"

using Metallic;
using Metallic.Material;
using Metallic.Shadow;

#include "VirtualShadowMaps/ParametersAndDiagnostics.slang"
#include "VirtualShadowMaps/ShadowDepthFragment.slang"
