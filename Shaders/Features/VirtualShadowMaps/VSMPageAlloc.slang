#language slang 2026
module VSMPageAlloc;

import ShaderCore;
import VirtualShadowMapGeometry;
import VirtualShadowMapCommon;
import VirtualShadowMapWorld;

#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapProjectionGrid.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapPhysicalPoolInterop.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapBatchInterop.h"
#include "../../../Source/Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"

using Metallic;
using Metallic.Shadow;

#include "VirtualShadowMaps/ParametersAndDiagnostics.slang"
#include "VirtualShadowMaps/BatchExecution.slang"
#include "VirtualShadowMaps/ProjectionGeometry.slang"
#include "VirtualShadowMaps/ShadowViewLOD.slang"
#if VSM_STATIC_PAGE_HZB
#include "VirtualShadowMapStaticHZB.slang"
#endif
#include "VirtualShadowMaps/PageReset.slang"
#include "VirtualShadowMaps/PageAllocation.slang"
#include "VirtualShadowMaps/SharedPhysicalPool.slang"
