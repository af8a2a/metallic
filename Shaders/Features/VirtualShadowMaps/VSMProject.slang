#language slang 2026
module VSMProject;

import ShaderCore;
import VirtualShadowMapGeometry;
import VirtualShadowMapReceiver;
import VirtualShadowMapCommon;
import VirtualShadowMapWorld;
import LightingCore;

#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapProjectionGrid.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapPhysicalPoolInterop.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapBatchInterop.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"

using Metallic;
using Metallic.Shadow;
using Metallic.Lighting;

#include "VirtualShadowMaps/ParametersAndDiagnostics.slang"
#include "VirtualShadowMaps/ProjectionGeometry.slang"
#include "VirtualShadowMaps/ReceiverReconstruction.slang"
#include "VirtualShadowMaps/ShadowSampling.slang"
#include "VirtualShadowMaps/PageLookup.slang"
#include "VirtualShadowMaps/DirectionalRayLookup.slang"
#include "VirtualShadowMaps/ShadowFiltering.slang"
#include "VirtualShadowMaps/LightGridMask.slang"
#include "VirtualShadowMaps/ShadowProjection.slang"
