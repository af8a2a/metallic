#language slang 2026
module VsmMark;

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

#ifndef VSM_DIRECTIONAL_MARK
#define VSM_DIRECTIONAL_MARK 0
#endif
#ifndef VSM_RECEIVER_COVERAGE_DIAGNOSTICS
#define VSM_RECEIVER_COVERAGE_DIAGNOSTICS 0
#endif
#if VSM_DIRECTIONAL_MARK && VSM_RECEIVER_COVERAGE_DIAGNOSTICS
#error The full-cone Mark candidate does not support the legacy per-ray receiver coverage records.
#endif

using Metallic;
using Metallic.Shadow;
using Metallic.Lighting;

#include "VirtualShadowMaps/ParametersAndDiagnostics.slang"
#include "VirtualShadowMaps/ProjectionGeometry.slang"
#include "VirtualShadowMaps/ReceiverReconstruction.slang"
#include "VirtualShadowMaps/ShadowSampling.slang"
#include "VirtualShadowMaps/LightGridMask.slang"
#include "VirtualShadowMaps/PageMarking.slang"
#include "VirtualShadowMaps/ReceiverMarking.slang"
