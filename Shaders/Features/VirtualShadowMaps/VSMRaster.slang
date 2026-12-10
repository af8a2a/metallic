#language slang 2026
module VSMRaster;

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
#include "VirtualShadowMaps/ShadowRaster.slang"
#if VSM_TWO_PASS_HZB
#include "VirtualShadowMaps/RasterHZB.slang"
#endif
#if VSM_CLUSTER_HYBRID_RASTER || VSM_TWO_PASS_HZB
#include "VirtualShadowMaps/HybridRaster.slang"
#endif
