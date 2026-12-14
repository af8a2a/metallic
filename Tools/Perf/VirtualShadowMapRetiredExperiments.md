# VSM experiment registry

[VirtualShadowMapBitset.py](VirtualShadowMapBitset.py) checks the experiment
before opening a case or launching an executable. Its live and retired sets
govern new captures. A historical protocol identifier can still be used by
`report` to verify a sealed package.

| Capture status | Experiment identifiers |
| --- | --- |
| Live | *(none)* |
| Retired | `cluster-bitset`, `directional-build`, `compact-build`, `directional-mark`, `mark-clipmaps`, `mark-page-size`, `mark-ray-pages`, `directional-projection`, `one-pass-projection` |

The old [four-arm Mark/culling experiment](VirtualShadowMapOptimization.py)
also rejects new runs. Remove retired properties from new graphs. The
`RETIRED_PROPERTIES` set includes both production and benchmark spellings.

## Compact / indirect build

The standalone `compact-build` experiment (including the 32-thread `vsmCompactMain`
candidate evaluated on 2026-12-14) failed confirmation and is **retired / archived
without adoption**. `VirtualShadowMapSettings::compactBuild` remains `false` by
default as a reproduction-only control; `instanceBuild` retains the shared
indirect-build infrastructure.

For correctness regression coverage of the retained path, run `MetallicRHITestsVSM`
with `--rhi-bindless --rhi-validation` and `--gtest_filter`:

- `virtual_shadow_map_compact_build_arguments` (10 production-kernel probes)
- `virtual_shadow_map_compact_build_equivalence` (72-state equivalence matrix)
- `virtual_shadow_map_profiling` (split `VSM build finalize` / `VSM build finalize publish` checks)

See the [split-finalize attribution and retirement decision](../../Documentation/VirtualShadowMapCompactBuild.md).

## Projection statistics

The grouped candidate regressed. Keep `benchmarkProjectionStatistics` off
in performance runs, including `compact-build`. It is a renderer replay
control with no live Bitset experiment identifier. The original local
evidence, if present, lives in `.cache/VSMProjectionStatistics/`. Builds,
samples and regression tests run without that directory.

For a current correctness check, run `MetallicRHITests` with
`--rhi-bindless --rhi-validation` and a GoogleTest filter such as
`--gtest_filter=*virtual_shadow_map_projection_statistics_mutation:*virtual_shadow_map_projection_equivalence`.
The mutation test compares reused and fresh programs when filter and control
settings change. The equivalence test checks the per-face reference against
the one-pass path, with and without debug output.

See the [retirement criteria](../../Documentation/VirtualShadowMapProductionOptimizations.md)
and [historical result](../../Documentation/VirtualShadowMapProjectionStatistics.md).

## Shadow LOD refined receiver (`shadowLODSmartBias`)

The refined-receiver screen-ray bias (`shadowLODSmartBias` / `shadowLODScreenRayLength`)
failed the warm-cache `<= +30%` `Shadows` overhead gate on RTX 5060 (`+374.76%` warm
`Shadows`, 95% CI `[+371.17%, +378.38%]`; Projection `+1,041.63%`, `+0.5835 ms`, of which
`74.9%` is far 2D DDA cluster decoding with `0` hits) and is **retired / archived as a
reproduction-only experimental control**. `VirtualShadowMapSettings::shadowLODSmartBias`
remains `false` by default and is **unavailable for warm-cache production** (hard constraint
documented and flagged by once-per-configuration `[VSMShadowLOD]` Pass diagnostics and
Inspector labels); `shadowLOD` (per-shadow-view GPU hierarchical DAG with always-on
`0.5 * shadowBias` depth guard) remains available as an opt-in production control
(`default = false`).

Historical scripts (`VirtualShadowMapLODImpact.py`, `VirtualShadowMapLODSelfShadow.py`,
`VirtualShadowMapLODSmartBias.py`, `VirtualShadowMapLODSmartBiasRefine.py`) remain
verify/report-only for retired protocols; live reproduction uses
[VirtualShadowMapShadowLODStudy.py](VirtualShadowMapShadowLODStudy.py) and
`MetallicRHITestsVSM` with `--rhi-bindless --rhi-validation` and `--gtest_filter`:

- `RHIRendering.virtual_shadow_map_shadow_lod_diagnostics` (Pass-side warning & dedup matrix)
- `RHIRendering.virtual_shadow_map_shadow_lod_motion_resize` (64-frame motion + 2 resizes, Hard & SMRT temporal)
- `RHIRendering.virtual_shadow_map_shadow_lod_large_scene_residency` (`ABeautifulGame.gltf` 574,528-tri residency)
- `RHIRendering.virtual_shadow_map_shadow_lod_projection_attribution` (6-stage Projection attribution + 13 counters)
- `RHIRendering.virtual_shadow_map_shadow_lod_filter_light_matrix` (34-row Hard/PCF/SMRT x Directional/Spot/Point matrix)

See the [Shadow LOD decision, attribution, and verification report](../../Documentation/VirtualShadowMapShadowLOD.md).
