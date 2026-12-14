# Streaming Software Rasterizer Attribution & Bit-Exact Fast-Path Candidates (Issue #25)

## Scope & Default Behavior

- **Production default unchanged**: Fixed wave32 devices continue to execute `streamClusterRasterGroup32Main` (`softwareRasterFastPath = "off"`).
- **Zero-overhead diagnostics**: The expanded 64-counter workload replay (`GPUDrivenStreamWorkload.slang`) only runs when `softwareRasterWorkload = true` in a debug/diagnostic frame and never enters timed frames or production dispatches.
- **Honest verification boundary (`Refs #25.`)**: The 51 GiB `ZorahFull` asset is not present in local CI/dev workspaces. Local GPU verification covers all `0..128` boundary cases, micro/sliver/horizontal/backface stress shapes, and real `VisibilityBufferPass` attribution + 3-round interleaved A/B on `Sponza` and `StandfordBunny`. Refreshing the `ZorahFull` Full-viewpoint baseline and `ZorahFull` four-entrypoint comparison remains host-gated until executed on a `ZorahFull`-equipped machine.

## 1. Opt-In 64-Counter SW Workload Attribution (`softwareRasterWorkload = true`)

`VisibilityHybridRasterizer::workloadBuffer()` is expanded from 16 to 64 `uint64_t` counters (`512` bytes), preserving indices `[0..15]` unchanged for backward compatibility with existing tools (`EditorRasterWorkload.h`):

| Counter Range | Names | Purpose |
|---|---|---|
| `[0..15]` | `clusters`, `triangles`, `uniqueVertices`, `nonemptyTriangles`, `bboxVisits`, `coveredSamples`, `atomicAttempts`, `bboxRows`, `emptyTriangles`, `sumWaveMaxRows`, `activeTriangleLanes`, `launchedTriangleLanes`, `bboxArea1To4`, `bboxArea5To16`, `maxBboxWidth`, `invalidClusters` | Existing workload totals (unchanged) |
| `[16..20]` | `rejectedZeroArea`, `rejectedBackface`, `rejectedEmptyBounds`, `rejectedDegeneratePlane`, `nonemptyZeroCovered` | Exact breakdown of the `emptyTriangles` setup rejections (`sum([16..19]) == emptyTriangles`) plus nonempty-bbox zero-coverage triangles |
| `[21..25]`, `[63]` | `bbox1x1Triangles`, `bboxSmallRectTriangles`, `bboxWideTriangles`, `bboxWideVisits`, `bboxWideCovered`, `bbox1x1ZeroCovered` | Direct sizing of SWR2 (`1x1` zero-covered setup savings) and SWR3 (`bboxWideVisits - bboxWideCovered` wasted wide-bbox iterations) |
| `[26..33]` | `bboxWidth1`, `bboxWidth2`, `bboxWidth3To4`, `bboxWidth5To8`, `bboxWidth9To16`, `bboxWidth17To32`, `bboxWidth33To64`, `bboxWidth65Plus` | Accepted-triangle bbox width histogram (`sum == nonemptyTriangles`) |
| `[34..41]` | `bboxHeight1` .. `bboxHeight65Plus` | Accepted-triangle bbox height histogram (`sum == nonemptyTriangles`) |
| `[42..50]` | `clusterTri0`, `clusterTri1To16` .. `clusterTri113To128` | Per-cluster `triangleCount` distribution (`sum == clusters`) |
| `[51..59]` | `clusterVert0`, `clusterVert1To16` .. `clusterVert113To128` | Per-cluster `vertexCount` distribution (`sum == clusters`) |
| `[60..62]` | `clustersVertexCapStarved`, `clustersTriangleCapFull`, `maxBboxHeight` | Diagnoses 128-vertex cap starvation (`vertexCount >= 120 && triangleCount < 96`) vs 128-triangle saturation (`triangleCount >= 120`) |

## 2. Independent Bit-Exact Fast-Path Candidates (`softwareRasterFastPath`)

All three wave32 candidates live in [GPUDrivenStreamGroupRaster.slang](../Shaders/Features/GPUDriven/GPUDrivenStreamGroupRaster.slang) and [HybridRasterTriangle.slang](../Shaders/Modules/GPUDriven/HybridRasterTriangle.slang), preserve `packVisibilityId(g_StreamSoftware.recordIndex, triangle)` (never renumbering by lane), and preserve the **exact reference barycentric depth expression** (`0` ULP difference; byte-for-byte packed depth/visibility parity):

| `softwareRasterFastPath` | Entrypoint | Optimization Isolated |
|---|---|---|
| `"off"` (default) | `streamClusterRasterGroup32Main` | Reference full-bbox rectangle scan |
| `"micro"` (SWR2) | `streamClusterRasterGroup32MicroMain` | When `all(lower == upper)` (`1x1` bbox), tests single-sample coverage before computing `stepX`/`stepY` and float depth-plane setup (`s0`, `e1`, `e2`, `determinant`) |
| `"scanline"` (SWR3) | `streamClusterRasterGroup32ScanlineMain` | For wide bboxes (`upper.x - lower.x >= 4`, i.e., width `>= 5` px), computes exact overflow-free unsigned integer row spans `[tMin, tMax]` via `hybridScanlineClipEdge` and iterates only covered pixels |
| `"adaptive"` (SWR2+SWR3) | `streamClusterRasterGroup32AdaptiveMain` | Combines `1x1` micro fast path + small rect (`width <= 4`) + wide-bbox scanline (`width >= 5`) |

To allow runtime A/B switching on a single frozen compiled graph without adding shader compile cost to ordinary runs, set `softwareRasterCompileFastPathVariants: true` (or `METALLIC_SW_GROUP_EXPERIMENT=1`) on `VisibilityBufferPass`.

## 3. Verification & Local / ZorahFull-Host Commands

### Bit-Exact Boundary & Coverage GPU Tests
```powershell
# All 323 boundary/shape cases x 7 entrypoints (WorkControl, Group32/64/128, Group32Micro/Scanline/Adaptive):
MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-validation --gtest_color=no `
  --gtest_filter="RHIRendering.stream_group_raster_boundaries:RHIRendering.hybrid_raster_depth_coverage_and_overflow:RHIRendering.stream_sw_raster_fastpath_ab"
```

### Local RTX 5060 Attribution & 3-Round Interleaved A/B (`Sponza` & `StandfordBunny`)
```powershell
$env:METALLIC_RUN_SW_RASTER_AB = "1"
MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-no-validation --gtest_color=no `
  --gtest_filter="RHIRendering.stream_sw_raster_fastpath_ab" --output-dir <out-dir>
python -B Tools/Perf/AnalyzeMeshletClusterFill.py --runtime-json <out-dir>\SwRasterFastPathAB.json
```

### Offline `.meshstream.bin` Cook Cluster-Fill Histogram (AC5, Local & ZorahFull Host)
```powershell
python -B Tools/Perf/AnalyzeMeshletClusterFill.py --meshstream <path/to/scene.gltf.meshstream.bin>
```

### Remaining ZorahFull-Host Gate (Asset Absent Locally)
On a host with `ZorahFull` installed, run the existing fixed-camera raster comparison with `workloadCounters = true` (which now automatically captures all 64 attribution counters through `EditorRasterWorkload.h`) and run `AnalyzeMeshletClusterFill.py --meshstream` against `ZorahFull`'s cooked `.meshstream.bin` to decide whether to promote `"micro"`, `"scanline"`, or `"adaptive"` to default and whether a 256-vertex cluster format evaluation is justified.
