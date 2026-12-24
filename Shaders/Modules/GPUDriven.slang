#language slang 2026
module GPUDriven;

import ShaderCore;
using Metallic;
import Material;
using Metallic.Material;

__include "GPUDriven/ConservativeOcclusion.slang";
__include "GPUDriven/GPUDrivenCullingCommon.slang";
__include "GPUDriven/GPUDrivenRasterCommon.slang";
__include "GPUDriven/GPUDrivenSceneCommon.slang";
__include "GPUDriven/HybridClusterBins.slang";
__include "GPUDriven/HybridRasterCommon.slang";
__include "GPUDriven/HybridRasterTriangle.slang";
__include "GPUDriven/MaterialBinningCommon.slang";
__include "GPUDriven/MeshletLOD.slang";
__include "GPUDriven/MeshletLODMetric.slang";
__include "GPUDriven/StreamAssemblyTransform.slang";
__include "GPUDriven/StreamAttributeDecode.slang";
__include "GPUDriven/StreamPatchSplitCommon.slang";
__include "GPUDriven/StreamRecomputeTangentsCommon.slang";
__include "GPUDriven/StreamSkinningCommon.slang";
__include "GPUDriven/StreamVoxelDDA.slang";
__include "GPUDriven/VisibilityStreamDecode.slang";
