# Production VSM paths

**The switches are retired; the implementations remain active.** For new captures,
[Bitset](../Tools/Perf/VirtualShadowMapBitset.py#L201-L224) rejects [four graph properties](../Tools/Perf/VirtualShadowMapBitset.py#L73-L84)
on both VSM passes, even when false: `directionalProjection`, `benchmarkDirectionalProjection`,
`propagatedMapping` and `benchmarkPropagatedMapping`. Only `compact-build` is a live
Bitset experiment. `report` can still verify sealed historical packages; see the
[experiment registry](../Tools/Perf/VirtualShadowMapRetiredExperiments.md).

## Light capabilities

Mark and Projection select their paths separately. Mixed lights can use the
per-face programs in the directional and local columns or share work. The
[per-face shader logs](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1383-L1392)
and [one-pass logs](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L349-L352)
identify compiled variants, not which mapping modes a frame used.

| Operation | Directional | Local (spot / point face) | Mixed / shared |
| --- | --- | --- | --- |
| [Mark page address](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ProjectionGeometry.slang#L309-L319) ([Issue #15 attribution](VirtualShadowMapMarkPageSize.md)) | Shift by `log2(pageSize)` (`VSM_MARK_PAGE_SHIFT`) | Shift `-1`: divide by page size | [Unified view Mark](../Source/Runtime/Render/Shadow/VirtualShadowMapsBatched.cpp#L58-L74) uses the common shift even for local jobs. |
| [Mark clipmap specialization](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L99-L102) | `VSM_MARK_CACHE_LEVELS = clipmapCount` | Fixed 12-slot bound, not 12 active mips | View Mark also compiles for 12; [jobs limit traversal](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageMarking.slang#L111-L145). |
| [SMRT ray-page Mark](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ReceiverMarking.slang#L496-L581) | Conservative directional footprint | Mark perspective ray samples, caching the last page per level | Branch by light type; Hard locals need no ray walk. |
| [Build](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1234-L1250) | Directional Build | Non-directional Build | Cluster culling and page bitsets remain active; compact Build is a separate choice. |
| [Propagated ancestors](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageFinalize.slang#L219-L291) | Mode 2: integer clipmap parent, matching scales and Z; reject outer parent pages | Mode 3: dyadic mip chain with identical projection rows | [Lookup](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L88-L125) uses each job's table. Mode 1 is self, 0 resumes search; a coarse target is not a fine ancestor hit. |
| [Per-face Projection](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1240-L1249) | `vsmProjectMain`, `VSM_DIRECTIONAL_PROJECTION=1` (orthographic) | Same entry, macro `0` (perspective) | [One face or per-face fallback](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L205-L244) retains each face's variant. |
| [One-pass Projection](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowProjection.slang#L560-L610) | Celestial job: directional-only core | Hard-only or filter-capable local core | `vsmProjectOnePassMain` specializes **per job**, not via a global directional macro. [Grid slots or job type](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowProjection.slang#L688-L733) select the path. |
| [Adaptive ray count (ARC)](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L380-L400) | SMRT subgroup early exit | [Local SMRT votes too](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L543-L563) | Requires `computeSubgroupBallotArithmetic`. Votes apply to participating lanes of the current light, not Hard/PCF or Mark. See [counters](VirtualShadowMapAdaptiveRayCount.md). |

**Mark page-size attribution ([Issue #15](https://github.com/af8a2a/metallic/issues/15)):**
The historical 2026-10-31 "Projection −35.30% regression" claim is **retracted**.
Independent 2026-12-14 two-binary RTX 5060 confirmation (`n = 3` ABBA blocks / `12` timing + `2` VVL diagnostic processes per workload, `0` VUIDs, 100% bit-exact parity, `vsmProjectMain` SPIR-V byte-identical) confirmed `VSM projection` is neutral across `prepare`, `dispatch`, and `publish` on both Sponza `1920×1080` SMRT `2×16` (`−0.04% [−0.26%, +0.19%]`; `Mark +4.45%`, `Shadows +1.09%`, `RenderGraph +0.39% [−0.50%, +1.27%]`) and low-Mark `768×512` SMRT `1×4` (`+0.01% [−0.31%, +0.33%]`; `Mark +5.19%`, `Shadows +0.92%`, `RenderGraph +0.41% [−0.63%, +1.45%]`). See [VirtualShadowMapMarkPageSize.md](VirtualShadowMapMarkPageSize.md) for the active default-switch inventory, SPIR-V SHA-256 audit, and full sub-span breakdown; directional Mark page-size specialization remains unconditionally active in production.

[Finalize and propagation](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1767-L1780)
run in order: `vsmPropagateMappingMain` rebuilds a [16-byte `uint4` per page](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageFinalize.slang#L294-L305)
after ownership is final. Distant single-page lights skip propagation; [batched Build](../Source/Runtime/Render/Shadow/VirtualShadowMapsBatched.cpp#L814-L819)
also omits zero-clipmap jobs. Count this work in Build, not Projection.

**One-pass does not guarantee one dispatch.** Multiple faces use it only with
subgroup ballot/arithmetic and projection statistics replay off. The
[celestial split](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L256-L337)
additionally requires a light grid, GPU work counters off, at least one single-face
directional in slot 0 or 1 and another non-celestial group, one common effective
PCF or SMRT mode for directionals, and only Hard locals. It [dispatches](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L493-L508)
one directional `vsmProjectMain` per celestial group, then a local-only one-pass
kernel (`VSM_ONE_PASS_DIR_FILTER_MODE=-3`). Otherwise the eligible batch stays
combined. [Unified Mark's split](../Source/Runtime/Render/Shadow/VirtualShadowMapsBatched.cpp#L597-L650)
has its own slot and activity checks and excludes layered caches.

## Sun and spot costs on OpenPBR

**Investigate page marking first for spot lights.** In this [single-light comparison](https://github.com/af8a2a/metallic/issues/19)
Mark took 38.07% of Shadows for the spot and 8.21% for the Sun. The spot's
Projection share was smaller even though its absolute time was higher.
These shares bound what eliminating a stage could save within Shadows if
everything else stayed fixed. They do not estimate the gain from any one
specialization.

| GPU interval | Sun µs | Sun % of Shadows | Spot µs | Spot % of Shadows |
| --- | ---: | ---: | ---: | ---: |
| Shadows | 175.32 [174.82–179.15] | 100 | 479.83 [478.50–487.34] | 100 |
| Mark | 14.42 [14.24–14.53] | 8.21 [8.02–8.26] | 183.16 [182.61–183.52] | 38.07 [37.75–38.45] |
| Build | 13.62 [13.42–14.21] | 7.82 [7.62–7.93] | 15.11 [15.02–15.20] | 3.10 [3.08–3.15] |
| Projection | 48.19 [48.02–48.30] | 27.47 [26.74–27.86] | 99.14 [97.79–99.38] | 20.60 [20.39–20.79] |

Each cell reports the median of six process medians. Brackets give their
minimum and maximum. Each percentage uses the stage duration divided by
the entire Shadows span in the same frame before taking medians.
The three stages exclude reset, allocation,
raster, temporal filtering and other pass work, so their shares need not sum
to 100%. Build includes propagation.

### Work and decisions

In separate validation runs both lights had 60,933 visible receivers per
post-warmup frame and one admitted face. The median `markSamplePositions`
counts were 51,762 for the Sun and 2,071,722 for the spot. The
[directional path](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ReceiverMarking.slang#L144-L149)
counts a footprint. The [local loop](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ReceiverMarking.slang#L566-L579)
counts [individual positions](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageMarking.slang#L111-L116),
with steps 0 through 16 for each of two rays.
These counters describe different work. A spot Mark experiment must preserve
the receiver's requested pages and visibility across perspective and mip boundaries.

- Keep [directional origin-plus-step sampling](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L254-L276).
  Skip linear UVZ increments for locals. [Perspective division and point-face selection](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L494-L501)
  depend on the dithered sample position.
- Keep the integer clipmap fallback in derived mode 2. A persistent `LODOffset`
  would duplicate parent selection and need invalidation on scroll, eviction
  and overflow recovery. This warm fixture cannot justify that extra state.
- Mixed one-pass Projection already [selects orthographic code for celestial jobs](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowProjection.slang#L560-L610).
  A global directional define would also affect perspective lights. Both timed
  arms used single-face Projection. Point lights, mixed dispatches and moving
  cameras remain unmeasured here.

### Replay

Run the [paired replay](../Tools/Perf/VirtualShadowMapLightCosts.py) from
the checkout root with an existing RHI build and a new output directory.

```powershell
python -B Tools/Perf/VirtualShadowMapLightCosts.py --exe $exe --output $output
```

The measurement used `0339dd0f`, Windows x64 Debug, RTX 5070 Ti and driver
621.01. Both arms used the OpenPBR LookDev camera at 768 × 512, fixed exposure,
no jitter or DLSS, 2,048 physical pages and temporal SMRT with two rays and
16 samples per ray. The spot retained the Sun's direction and color, with
its emitter three metres from (0, 1, 0). Cone and range attenuation change
illumination. This comparison measures workloads without assuming image equivalence.

Each light had one 48-frame diagnostic process with Vulkan synchronization
validation and work counters. Timing used three Sun–spot–spot–Sun blocks
with detailed GPU timestamps enabled and both validation and work counters
disabled. Each fresh timing process excluded 32 warmup frames and retained
all 64 subsequent frames. The longest Shadows span was 4.72 ms. Disk caches
were retained and the GPU was shared. The serialized preview measures GPU
spans without interactive presentation.
`LightCosts.json` contains counters, process medians and ranges. The individual
packages retain the frame records and executable hashes.

## Archived results and outstanding evidence

These are historical pass timings, not current gains or presented FPS. A new
comparison needs identified reference and production binaries, not retired keys.

- [Mapping (issue 9)](https://github.com/af8a2a/metallic/issues/9): **closed on 2026-12-14** —
  see [VirtualShadowMapPropagatedMapping.md](VirtualShadowMapPropagatedMapping.md).
  Propagated mappings remain unconditionally active with retired switches on both
  passes. Current two-binary no-override RTX 5060 verification (`44/44` processes,
  `12` byte-matched PNG/HDR/depth/shadow frames, `0` VUIDs, `3` ABBA timing blocks,
  `2` Build attribution blocks) shows Mixed `projectionMs` `+1.67%` (`-10.64 µs`,
  `-39.5%` loads) and Sponza `projectionMs` `-9.43%` (`+10.30 µs`), with
  unconditional warm-frame `vsmPropagateMappingMain` (`+9.71 µs` Sponza /
  `+40.44 µs` Mixed Build) yielding full-budget warm `graphMs` deltas of `-1.76%`
  (`[-2.43%, -1.08%]`) on Sponza and `-0.87%` (`[-1.38%, -0.36%]`) on Mixed;
  clean-warm propagation skip and directional ABI trimming are documented as
  follow-up optimizations.
- **Mixed equivalence:** closed by [`virtual_shadow_map_propagated_mapping`](../tests/rhi/VirtualShadowMapPropagatedMappingTests.cpp#L130-L460)
  (19 probes + dead local mip-slot preservation) and
  [`virtual_shadow_map_propagated_mapping_mixed_equivalence`](../tests/rhi/VirtualShadowMapQualityTests.cpp#L4296-L4900)
  (`40/40` frames in both `mapped` and `native` memory modes, `0` VUIDs):
  single-face `VirtualShadowMapPass` vs `VirtualShadowMapLightsPass` parity (`4`
  frames), simultaneous directional mode-2 + spot mode-3 + point mode-3
  fine-ancestor witnesses in one-pass mixed runs (`28` frames, with 2 PTXAS 1-ULP
  Room SMRT boundary deltas logged in `crossFaceSmrtStepDeltas`), and separate
  counters-off celestial/local split equivalence (`8` frames).
- [Directional Projection (issue 12)](https://github.com/af8a2a/metallic/issues/12): **confirmed on 2026-12-15 (`confirm_keep_production_default`)** —
  see [VirtualShadowMapDirectionalProjection.md](VirtualShadowMapDirectionalProjection.md).
  Two-binary no-override RTX 5060 confirmation (`n = 3` ABBA blocks / `12` timing + `2` VVL diagnostic processes per workload, `0` VUIDs, zero spread warnings)
  passed the `RenderGraph ≥ −2%` guard and converged `Build` CI width `< 1%` across all three separated paths:
  Sponza single-face (`Projection +39.12% [+38.96%, +39.28%]`, `Shadows +25.48%`, `RenderGraph +9.51% [+7.53%, +11.46%]`, `Build +0.09% [−0.26%, +0.44%]`),
  Mixed combined one-pass (`Projection +10.58% [+10.43%, +10.74%]`, `Shadows +4.08%`, `RenderGraph +3.15% [+2.62%, +3.68%]`, `Build −0.01% [−0.13%, +0.12%]`),
  and Mixed split one-pass (`Projection +42.07% [+42.03%, +42.10%]`, `Shadows +19.83%`, `RenderGraph +12.96% [+12.41%, +13.50%]`, `Build +0.01% [−0.01%, +0.04%]`).
  Directional specialization remains unconditionally active as production default across per-face, combined one-pass celestial jobs, and split one-pass.

## Rejected and retired candidates

**Grouped Projection statistics regressed in discovery.** Both passes default
`benchmarkProjectionStatistics` to false. The explicit control still provides
a per-face reference for checking receiver ownership, debug pixels and counters
against the one-pass light grid. PCF and SMRT use the regular counter path.
The alternate Hard identity does no grouped accumulation.

Keep that control only while an active replay or correctness test needs it.
Once the per-face reference has independent coverage and no replay depends on
the switch, retire its parser, inspector setting, permutation and log field
together. The [decision and measurements](VirtualShadowMapProjectionStatistics.md)
describe the historical limits and the evidence needed for a new candidate.
