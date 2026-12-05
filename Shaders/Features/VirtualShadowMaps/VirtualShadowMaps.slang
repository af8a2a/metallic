#language slang 2026
module VirtualShadowMaps;

#if VSM_PROPAGATED_MAPPING_PROBE
__include "../../../tests/rhi/shaders/VirtualShadowMapPropagatedMappingProbe.slang";
#endif

import ShaderCore;
import Material;
import MaterialProgram;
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

// Incompatible diagnostic permutations are rejected at the module boundary.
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
using Metallic.Material;
using Metallic.Shadow;
using Metallic.Lighting;

// Compatibility union module for RHI tests and probes. Production passes compile
// lean stage modules (VsmMark, VsmPageAlloc, VsmBuild, VsmRaster, VsmDepthFragment, VsmProject).
#include "VirtualShadowMaps/ParametersAndDiagnostics.slang"
#include "VirtualShadowMaps/BatchExecution.slang"
#include "VirtualShadowMaps/ProjectionGeometry.slang"
#include "VirtualShadowMaps/ShadowViewLOD.slang"
#if VSM_STATIC_PAGE_HZB
#include "VirtualShadowMapStaticHZB.slang"
#endif
#include "VirtualShadowMaps/ReceiverReconstruction.slang"
#include "VirtualShadowMaps/ShadowSampling.slang"
#include "VirtualShadowMaps/PageLookup.slang"
#include "VirtualShadowMaps/DirectionalRayLookup.slang"
#include "VirtualShadowMaps/ShadowFiltering.slang"
#include "VirtualShadowMaps/LightGridMask.slang"
#include "VirtualShadowMaps/PageMarking.slang"
#include "VirtualShadowMaps/PageReset.slang"
#include "VirtualShadowMaps/ReceiverMarking.slang"
#include "VirtualShadowMaps/PageAllocation.slang"
#include "VirtualShadowMaps/SharedPhysicalPool.slang"
#include "VirtualShadowMaps/ClusterCulling.slang"
#include "VirtualShadowMaps/BuildWork.slang"
#include "VirtualShadowMaps/PageFinalize.slang"
#include "VirtualShadowMaps/ShadowRaster.slang"
#include "VirtualShadowMaps/ShadowDepthFragment.slang"
#if VSM_TWO_PASS_HZB
#include "VirtualShadowMaps/RasterHZB.slang"
#endif
#if VSM_HIERARCHY_HZB && VSM_INSTANCE_BUILD && VSM_COMPACT_BUILD
#include "VirtualShadowMaps/HierarchyHZB.slang"
#endif
#if VSM_CLUSTER_HYBRID_RASTER || VSM_TWO_PASS_HZB
#include "VirtualShadowMaps/HybridRaster.slang"
#endif
#include "VirtualShadowMaps/ShadowProjection.slang"
