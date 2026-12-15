# Sponza VSM Sample

`MetallicVSMSample` renders Sponza (`1920×1080`, fixed LOD 0 GPU-driven mesh-shader rasterization, hardware visibility buffer, no RT/CLAS) to showcase near-to-far Virtual Shadow Maps across courtyard tiles, column bases, arcades, and end walls.

## Assets & Graph

- **Scene**: [`Asset/Sponza/SponzaVSM.metallic_scene.json`](../Asset/Sponza/SponzaVSM.metallic_scene.json) (sun direction `(-0.30, -0.94, -0.16)`, color `(1.0, 0.93, 0.82)`, illuminance `6.0`, `angularRadius = 0.00465`, environment HDRI intensity `0.25`, fixed manual exposure `EV100 = 0.0`).
- **Graph**: [`Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json`](../Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json) (`VBuffer -> Shadows -> Deferred -> AutoExposure -> FinalBlit <- ColorGrading`; camera `eye = (8.7, 1.65, 0.15)`, `center = (-8.0, 1.3, -0.3)`, `fovDegrees = 60`).
- **DLSS-SR variant**: [`Pipelines/Samples/virtual_shadow_map_sponza_dlss.metallic_graph.json`](../Pipelines/Samples/virtual_shadow_map_sponza_dlss.metallic_graph.json) keeps the same scene, camera, and VSM settings with camera jitter and Streamline DLSS-SR reconstruction.

## VSM Settings

The authored sample graph ([`virtual_shadow_map_sponza.metallic_graph.json:40-64`](../Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json#L40-L64)) configures:

- `pageSize = 128`, `virtualPagesPerAxis = 128`, `clipmapCount = 6`, `physicalPageBudget = 2048`, `firstClipmapExtent = 1.0`, `cacheEnabled = true`, `cacheLayering = true`, `receiverFootprint = true`.
- `filter = "smrt"`, `smrtRayCount = 2`, `smrtSamplesPerRay = 16`, `smrtMaxRayLength = 10.0`, `smrtMaxRayAngle = 0.03`, `smrtTemporalEnabled = true`, `smrtTemporalMaxFrames = 32` (`pcfRadius = 1.0` when switched to PCF).
- Adaptive ray count (ARC) is enabled automatically on devices supporting `computeSubgroupBallotArithmetic` ([`VirtualShadowMapsRecord.cpp:99`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L99)).

## SMRT 2x16 Sample vs. 8x8 Settings Default

The sample graph deliberately overrides the C++ settings default in [`VirtualShadowMaps.h:129-130`](../Source/Runtime/Render/Shadow/VirtualShadowMaps.h#L129-L130):

| Configuration | `smrtRayCount` | `smrtSamplesPerRay` | Total Samples / Receiver (No ARC) | Primary Role |
| --- | ---: | ---: | ---: | --- |
| **Authored Sponza sample** ([`virtual_shadow_map_sponza.metallic_graph.json:53-54`](../Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json#L53-L54)) | `2` | `16` | `32` | Low-ray temporally stabilized showcase (`smrtTemporalMaxFrames = 32`): trades per-frame ray count for `2×` finer depth stepping (`16` steps along the `10 m` search distance) to preserve thin-blocker accuracy along the courtyard colonnades while relying on temporal accumulation for penumbra convergence. |
| **Production struct default** ([`VirtualShadowMaps.h:129-130`](../Source/Runtime/Render/Shadow/VirtualShadowMaps.h#L129-L130)) | `8` | `8` | `64` | General-purpose default for scenes without long static temporal convergence (camera cuts, disocclusions, multi-light mixed scenes, or graphs that omit explicit SMRT overrides). |

### Side-by-Side RTX 5060 Pass Timings (`2026-12-14`, `1920×1080`, 3-Block ABBA)

Full methodology, CIs, joint counters, and pixel-diff inventories are recorded in [`VirtualShadowMapAdaptiveRayCount.md`](VirtualShadowMapAdaptiveRayCount.md):

| Sponza `1920×1080` Config | `projectionMs` (ARC-off -> ARC-on) | ARC Gain (`projectionMs`) | `shadowsMs` (ARC-on) | `graphMs` (ARC-on) | Saved Rays (ARC) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Sample `2×16`** | `0.790 -> 0.804 ms` | `-1.97%` (`umbra = 0%`) | `1.518 ms` | `4.779 ms` | `3.14%` |
| **Default `8×8`** | `1.430 -> 0.903 ms` | **`+36.84%`** (`umbra = 63.19%`) | `1.616 ms` | `4.884 ms` | **`70.44%`** |

Key takeaways when interpreting Sponza benchmarks:

1. **Do not use `2×16` alone to judge ARC**: at `2` rays, umbra early-exit cannot trigger (`umbraEarlyExitRate = 0%`), so subgroup voting adds `~14.6 µs` on `2×16` while saving `526.4 µs` (`+36.84%` Projection, `+9.81%` RenderGraph) at the `8×8` production default.
2. **ARC narrows the `2×16` vs `8×8` gap**: without ARC, `8×8` Projection is `1.81×` slower than `2×16` (`1.430` vs `0.790 ms`). With ARC active on `modernization`, `8×8` costs only `+0.099 ms` Projection / `+0.105 ms` RenderGraph (`+2.2%`) above `2×16` while tracing `4×` more rays per frame in penumbra regions.
3. **Production guidance**: keep `2×16` + 32-frame temporal accumulation for the static/slow-camera Sponza sample showcase (`16` depth steps/ray along `10 m` rays); use the `8×8` struct default (or `8×16` as in [`gpu_driven_realtime_vsm.metallic_graph.json`](../Pipelines/Samples/gpu_driven_realtime_vsm.metallic_graph.json)) when faster single-frame penumbra convergence or multi-light stability is prioritized.
