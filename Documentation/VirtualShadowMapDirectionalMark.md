# VSM Mark tile preparation

**Retain the per-face grid.** The [multi-light-only A/B](#multi-light-only-ab)
for [issue 20](https://github.com/af8a2a/metallic/issues/20) eliminated
list generation on all single-light controls. Mixed saved 8.06% in the
inclusive Mark window and 4.29% in Shadows. With two directional lights
at the original Sponza pose, the list increased Mark time by 25.54% and
Shadows time by 3.17%. Light count alone cannot predict a win.
The [Sponza reference](#establishing-a-repeatable-sponza-reference)
now separates initial streaming from shadow warmup.
This resolves the [open measurement question](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/VirtualShadowMapDirectionalMark.md#L92-L94).
Production shaders, counters and runtime defaults are unchanged.

## Original measurements

The fixed 768×512 views each have 6,144 tile coordinates. These are medians of
the final 32 frames of separate 64-frame validation runs. The depth hash was
stable within each window. The frames describe one pose per scene.

| Per frame | Sponza | Mixed |
| --- | ---: | ---: |
| Valid depth pixels | 391,471 | 60,933 |
| Empty tiles | 20 (0.33%) | 5,130 (83.50%) |
| Admitted lights / Mark dispatches | 1 / 1 | 4 / 9 |
| Total group preparations | 6,144 | 55,296 |
| Preparations on empty tiles | 20 | 46,170 |
| Repeats across distinct lights | 0 | 18,432 |
| Extra faces of the same light | 0 | 30,720 |
| `markReceiverDispatches` | 391,471 | 539,779 |
| `markSamplePositions` | 265,557 | 14,311,093 |
| `markLevelTests` | 312,504 | 5,847,307 |
| Net groups removable under the list model | −6,124 (−99.67%) | 40,026 (72.38%) |

Mixed used the OpenPBR Sun, Moon, point and spot. Each tile was prepared
nine times. After one initial preparation there were three more for distinct
lights (33.33% of all preparations) and five more for the point
light's additional faces. Together that is 49,152 repeated preparations (88.89%).
This counts repeats of the same screen coordinate. Each face still
owns its own page requests and hash contents.
Empty and repeated groups overlap and must never be added.

### How the counts were obtained

1. [Per-face Mark](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1622-L1633)
   launches the full grid with `unifiedMark` and `distantLightSinglePage` off.
   Check the admitted light table against the number of `VSM mark` scopes
   and their dispatch children. Disabled light slots do not count.
2. [Each group](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ReceiverMarking.slang#L630-L642)
   clears the hash, stages depth and synchronizes before receiver rejection.
   Read the same frame's D32 depth and count a tile as empty if all in-bounds
   center pixels are zero under [reversed Z](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ReceiverReconstruction.slang#L170-L206).
   Exclude the normal reconstruction halo and dispatch tail.
3. Check each directional face's v7 `markReceiverDispatches` against the valid
   pixel count. [Light-domain tests](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ReceiverMarking.slang#L429-L443)
   can reject local receivers. In Mixed, each filtered point face counted
   60,933 receivers and the spot counted 52,315. The three workload totals
   alone cannot locate empty tiles. A zero level-test count does not prove
   that a face skipped setup.

### Cost and decision rule

[The replay](../Tools/Perf/VirtualShadowMapMarkTiles.py) writes `Budget.json`
before launching a process. Either threshold qualifies a view for a trial.

- **X ≥ 10% of Mark GPU time** requires isolated empty-group preparation
  timings. The dispatch mixes occupied and empty groups, so X is unavailable.
- **Y ≥ 25% fewer groups** requires a quarter of baseline group launches to
  remain removable after charging one producer group per view tile. This
  leaves headroom for list overhead. For T tiles, E empty tiles and F faces,
  compare F × T with T + F × (T − E). Report the signed difference divided
  by F × T. The model gives no credit for reusing work on occupied tiles.
  It excludes scans, synchronization, argument generation and list traffic.

The original budget was written on 2026-12-13 at 14:59:28 UTC+8, before
the first process. Its SHA-256 was
`38fa98084c61f2ce80dda77aa3bf8f8ef3c36ec119161a159739605963a40d8d`.

For context, six fresh processes ran in Sponza, Mixed, Mixed, Sponza,
Sponza, Mixed order with detailed GPU timestamps. Work counters and
validation were off. Each process discarded 32 of 96 frames. We summed
the per-face `VSM mark` parent intervals per frame, including dispatch
and publication, without adding child scopes. The median of the three
process medians was **26.16 µs** for Sponza (24.976, 26.512, 26.160 µs)
and **409.95 µs** for Mixed (409.952, 410.160, 405.968 µs). These are
whole-stage times for different loads. Subtracting them or scaling them
by the empty fraction would not isolate preparation time.

### Repeatability

A second run of all eight processes reproduced both 32-frame windows'
tile, receiver and sample counts and raw depth, visibility, shadow and HDR hashes.
The second Mark medians were 26.42 µs and 403.90 µs respectively. Mixed
again had 5,847,307 level tests. Sponza's adaptive budget settled at 1,649
pages instead of 1,634. Its [resolution bias](../Source/Runtime/Render/Shadow/VirtualShadowMapResolution.h#L125-L130)
was 1.02670 instead of 1.02912 and its level count was 312,585 instead of
312,504. Both runs used the same renderer. Neither the tile test nor the
decision depends on which clipmap a receiver selects.

Two further Sponza A/A checks used the [profiling fixture controls](../tests/rhi/VirtualShadowMapSceneTests.cpp#L3782-L3788)
(`demandDrivenBudget=false`, `maxPagePoolLoadFactor=0`). Each check
ran two independent 64-frame diagnostics and compared frames 32–63.
These checks are separate from the budget and timed runs above.

| Fixed pool | Fine pages requested / allocated | Level tests | Shadow / HDR comparison |
| --- | ---: | ---: | --- |
| 2,048 | 4,740 / 2,047 | 400,831 | 58–64 shadow pixels differed per frame. HDR also differed. |
| 6,144 | 4,740 / 4,740 | 400,831 | 58–71 shadow pixels differed per frame. HDR also differed. |

[One page is reserved](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageAllocation.slang#L103-L108).
The 2,048-page control dropped 2,693 requests. Image differences persisted
without overflow in the larger pool. Neither original
fixed control qualifies as an exact image reference. Both original adaptive
views had zero overflow in both measurement windows. Every Sponza
diagnostic had the same 20 empty tiles.

### Establishing a repeatable Sponza reference

The original 6,144-page pair already diverged in warmup frame 1. One
process counted 391,448 receivers and the other 391,447. By frame 2 the
stream had 369 versus 420 active geometry pages. Both converged to 503.
The earlier image differences survived into the measurement window even
after depth and visibility converged.

For this camera the acceptance runner now holds Shadows inactive on
frames 0–15 with `shadowStartFrame=16`. It keeps the original 32-frame
warmup and enables the normal pass, including temporal sampling, for
frames 16–63. This isolates shadow history and resolution feedback from
initial refinement. The first active frame in every process saw 503 active
geometry pages and 391,471 receivers. The option is off unless requested.

| Sponza pair | Level tests | Fine page overflow | Different shadow / HDR frames |
| --- | ---: | ---: | ---: |
| Adaptive 2,048 | 311,496 | 0 | 0 / 0 |
| Fixed 2,048 | 400,831 | 2,693 | 0 / 0 |
| Fixed 6,144 | 400,831 | 0 | 0 / 0 |

The fixed 6,144 test needed 1,071,496 build items on the first active
frame. The original 1,048,576 limit rejected that run. Only this stress
case used a 2,097,152 item limit. The fixed 2,048 case remains an overflow
control. The A/B uses the adaptive reference with the original budget.

Each pair used fresh processes. We checked all four raw images (depth,
visibility, shadow and HDR), per-face receiver, sample and level counts,
light entries, page budgets, resolution diagnostics and public statistics
for every frame from 32 to 63. The test checks actual light admission as
well as the manifest so a renderer that ignores the option cannot pass.
The replay stops before timing on a mismatch. The original single-run
packages remain readable under their original policy.

## Mixed A/B protocol

Compare the present per-face launcher (A) with one shared, current-frame
list of occupied screen tiles (B). Keep partitioning by light and face,
including all six filtered point faces. Preserve original pixel coordinates,
the depth halo and full workgroup participation at barriers. Never cull by
normal, material sidedness or one canonical point face.

- Before timing, replay Mixed plus dense Sponza, Dense and SkyExterior
  controls. Include partial edge groups, motion and an empty-to-occupied
  transition. The [rejected Projection receiver-tile experiment](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/VirtualShadowMapReceiverTile.md#L1-L7)
  changed Dense level-test counts and regressed SkyExterior. Stop on any
  difference in the three per-face Mark counters above, requested page sets,
  public statistics, raw depth, shadow or HDR, or any validation errors.
- Verify A against itself first. Match the resolved per-light budgets and
  resolution biases frame by frame. Use the fixed controls above to isolate
  any drift, then check production feedback separately. Block timing until
  the reference itself passes the equality checks. Record
  [`markPageRequests`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageMarking.slang#L41-L63)
  separately because hash collisions can repeat a publication. Compare
  actual page identities even when publication counts match.
- Freeze both binaries, shader hashes, graph, camera route, cache policy,
  page budgets and sampling before timing. Run three independent ABBA blocks
  per view, 96 frames per fresh process, discard exactly 32 warmups. Disable
  validation and workload counters. Keep all remaining samples.
- Compare the whole GPU interval from the first depth consumer through the
  final Mark publication. Include list clear, classification, compaction,
  indirect arguments, producer/consumer barriers and every list read. Count
  shared work once per view. Report scratch bytes, Shadows and RenderGraph
  alongside that interval. Use paired block log ratios with 95% intervals.
  Require a positive lower bound on inclusive Mark savings in Mixed and
  exclude regressions above 2% in Shadows or RenderGraph on every view.
  Otherwise retain A.

## Multi-light-only A/B

The [benchmark revision](https://github.com/af8a2a/metallic/commit/59601b6cd2ecb9fd748c92ede64afe3854dd7d3f)
checks `admittedCount > 1` after filtering disabled and over-budget lights.
A always launches the original grid. B requests `benchmarkMarkList`.
With one admitted light, B skips scratch allocation, list compilation and
generation, and uses the same direct dispatch and Mark SPIR-V as A.
With multiple lights, one producer builds the list before the first Mark
dispatch. Every face reads that list. The test uses per-face Mark with
`unifiedMark` and `distantLightSinglePage` off and at most 65,535 tiles.

### Correctness and coverage

We repeated the [protocol](#mixed-ab-protocol) with the same streaming
warmup and thresholds. All 27 A/A/B diagnostic processes passed Vulkan
synchronization validation with zero messages. Across 99 captured frame
triples, depth, visibility, shadow and HDR matched byte for byte. All 480
per-face page request sets matched. Each post-warmup frame agreed on the
three Mark counters per face, public statistics, budget and resolution
feedback. Repeated publications varied even between A runs. For example,
Mixed median `markPageRequests` was 17,577 / 17,575.5 / 17,575.5.

- Sponza and Mixed reproduced both 32-frame references from `7d65cb52`.
  Sponza, Dense and SkyExterior all skipped the list. The Motion check
  again covered 542 empty-to-occupied transitions at 767×511.
- Point admitted one light from four slots. All six faces kept direct
  dispatches. The 2,048-page run had up to 377 post-warmup fine-page
  overflows in each arm. A separate 4,096-page A/A/B check had zero
  overflow and peak demand of 2,898. Both Point checks were untimed.
- LocalPair used the same point and spot as Mixed, with both celestial
  lights disabled. Its seven faces shared one list. SunMoon used two
  directional lights at the Sponza pose and shared one list across
  two faces. Mixed shared one across nine faces.

### Cost with the admission check

These are fresh measurements on Windows x64 Debug, RTX 5070 Ti, in the
serialized Vulkan preview. Each view used three ABBA blocks. The 60
processes contributed 3,840 frames after warmup. Validation and workload
counters were off. The list column is part of B's inclusive window. A dash
means no producer and no list scratch. Active views use 24,588 bytes per
view in flight. Positive paired savings mean faster. Brackets show 95%
Student intervals from the three block log ratios.

| View | A → B window (µs) | B list (µs) | Window savings | Shadows savings | RenderGraph savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 897.91 → 825.77 | 10.84 | +8.06% [+7.69, +8.43] | +4.29% [+4.05, +4.54] | +0.28% [−9.59, +9.26] |
| SunMoon | 71.61 → 89.98 | 12.46 | −25.54% [−27.56, −23.56] | −3.17% [−5.11, −1.26] | +19.07% [−194.59, +77.77] |
| Sponza | 26.37 → 26.18 | — | +0.26% [−1.21, +1.71] | −0.01% [−0.95, +0.91] | −9.61% [−31.36, +8.53] |
| Dense | 27.06 → 27.26 | — | −0.36% [−2.10, +1.36] | −0.33% [−0.73, +0.07] | −1.00% [−6.24, +3.99] |
| SkyExterior | 17.76 → 17.74 | — | +0.15% [−0.68, +0.97] | −0.42% [−1.76, +0.91] | −2.11% [−28.12, +18.61] |

The group model predicts 40,026 fewer groups in Mixed. SunMoon had
only 20 empty tiles out of 6,144. Skipping 40 empty face groups cost
6,144 producer groups, an increase of 6,104 groups before synchronization
and list traffic. The 95% interval for SunMoon Shadows includes regressions
above 2%. The shared GPU also left the Mixed RenderGraph interval too wide
to establish an end-to-end gain. We retained A under the original rule.

To rerun the primary eight diagnostic views and five timed views, build
`MetallicRHITests` at the benchmark revision above. Use a fresh directory
and run from that revision's root. Omit `--exe` to verify existing packages.
The additional pressure check repeated Point diagnostics with
`physicalPageBudget=4096` and is separate from this schedule.

```powershell
python -B Tools/Perf/VirtualShadowMapMarkList.py $output --exe $exe
```

## Mixed A/B result

The first experiment built a list even for a single light. It reduced the
inclusive GPU interval on Mixed. All three single-light controls regressed
in Shadows.
The Mixed RenderGraph interval was too wide to exclude a 2% regression.

### Establishing a matched workload

An initial Mixed trial without the streaming warmup failed the image
check at frame 32. Its two arms already disagreed in frame 1 (422,264
versus 529,050 receiver dispatches), before refinement had settled.
We rejected that pair and used the same 16-frame streaming warmup
in **every** diagnostic and timing arm. The corrected Mixed window had
539,779 receiver dispatches, 14,311,093 sample positions and 5,880,569
level tests. The earlier occupancy decision and thresholds stayed fixed.

We ran A twice and B once on each of five views. All 15 independent
diagnostic processes passed synchronization validation with zero messages.
All 32 post-warmup frames agreed on the three per-face counters,
statistics, budget and resolution feedback. For each capture we compared
raw depth, visibility, shadow and HDR plus per-face SHA-256 hashes of the
fine page request bits in virtual page order. We checked their population
against the allocator. All 79 captured frame triples and 375 face request
sets matched. No post-warmup frame had fine-page overflow.

| View | Empty tiles | Captured frames per arm | Coverage |
| --- | ---: | ---: | --- |
| Mixed | 5,130 | 32 | Four lights, nine faces |
| Sponza | 20 | 32 | Adaptive, one Sun |
| Dense | 0 | 5 | Sponza, eye (8, 2, 0) looking at (0, 0, 0) |
| SkyExterior | 3,324 | 5 | Sponza, eye (17, 13, 0) looking at (0, 12, 0) |
| Motion | 5,132 | 5 | Mixed, 767×511, sinusoidal X translation of amplitude 0.23 and period 32 |

Dense and SkyExterior are replacement poses. The old archived camera
manifests were unavailable. The five-frame checks used frames 32, 40,
48, 56 and 63. Motion witnessed 542 empty-to-occupied transitions across
the four sample gaps and covered partial groups on both axes.

### GPU measurements

A and B used the same executable. B cleared three indirect argument words,
classified one 8×8 group per tile, appended occupied coordinates and
published the list once. Each face used an indirect dispatch and retained
the original halo, lane coordinates and barriers. Both resolutions needed
24,588 bytes of scratch per view in flight (6,144 packed coordinates plus
12 bytes of arguments). Shader and renderer sources, binaries, manifests
and process results were checked against the experiment packages.

The inclusive interval starts at the first Mark timestamp and ends at the
last Mark publication. It includes list setup and interleaved per-face reset
and allocation work. The list column is already included in B. Times are
medians of six process medians per arm, in µs.

| View | A window | B window | B list | Window savings [95%] |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 898.56 | 829.49 | 11.00 | +7.64% [+6.60, +8.67] |
| Sponza | 26.17 | 44.14 | 12.50 | −69.27% [−70.65, −67.89] |
| Dense | 27.26 | 45.39 | 12.74 | −66.49% [−75.64, −57.81] |
| SkyExterior | 17.58 | 31.28 | 12.03 | −78.48% [−82.01, −75.01] |

| View | Shadows A → B | Shadows savings [95%] | RenderGraph A → B | RenderGraph savings [95%] |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 1,505.86 → 1,444.98 | +3.99% [+3.60, +4.38] | 3,549.45 → 3,603.48 | −7.30% [−61.89, +28.88] |
| Sponza | 208.02 → 229.02 | −10.18% [−12.68, −7.73] | 1,357.82 → 1,484.08 | −2.72% [−36.90, +22.92] |
| Dense | 202.43 → 222.26 | −9.74% [−11.06, −8.44] | 1,365.21 → 1,363.27 | −1.35% [−15.90, +11.37] |
| SkyExterior | 208.58 → 225.20 | −7.74% [−10.19, −5.34] | 1,169.64 → 1,191.53 | −3.58% [−26.42, +15.14] |

Positive savings mean faster. Percentages use the mean of three paired
ABBA block log ratios with two-sided 95% Student intervals (two degrees
of freedom). They need not equal the ratio of the displayed medians.
The 48 fresh processes contributed 3,072 measured frames. No samples
were discarded beyond the scheduled warmup.

Summing only the nine Mixed Mark scopes gave 404.84 → 263.82 µs
(34.87% savings). That narrower measure omits interleaved work.
The 7.64% inclusive saving and 3.99% Shadows saving do not establish
a frame-time improvement. The implementation, switch and temporary
instrumentation were removed. No production shader or default changed.

## Reproduce the baseline

Run from the repository root with NumPy, an existing `MetallicRHITests`
executable and a new directory outside the checkout. The second command
verifies the sealed packages and recomputes the report without a GPU run.

```powershell
python -B Tools/Perf/VirtualShadowMapMarkTiles.py $output --exe $exe
python -B Tools/Perf/VirtualShadowMapMarkTiles.py $output
```

The first command now repeats both views before timing. Use an executable
that supports `shadowStartFrame` for new captures.
`MarkTiles.json` contains per-frame counts, the decision and separate process
times. The original `netGroups` and `netPercent` still drive the Y threshold.
`multiLightNetGroups` and `multiLightNetPercent` model the second experiment.
They report zero for a single light, including a six-face point light.
The baseline reader rejects a list generation scope even if all dispatches
are present.

The original experiment used renderer `0339dd0f`, Windows x64 Debug,
RTX 5070 Ti driver 621.01, core-only bindless preview and fixed cameras
without jitter. Both diagnostic processes passed Vulkan synchronization
validation with zero messages. The GPU was shared. Timings describe this
serialized preview only.
