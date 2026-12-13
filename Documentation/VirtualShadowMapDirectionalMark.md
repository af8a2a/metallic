# VSM Mark tile preparation

**Sponza stays on the full grid. Mixed qualifies for a controlled A/B.**
For [issue 20](https://github.com/af8a2a/metallic/issues/20), a shared receiver list
could skip enough 8×8 groups to justify testing it on the mixed-light view.
The estimate concerns workgroup counts. GPU savings remain unmeasured.
This resolves the [open measurement question](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/VirtualShadowMapDirectionalMark.md#L92-L94).
No list, shader variant, counter or runtime default changed.

## Measurements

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
  difference in per-face Mark counters (including level tests), requested pages,
  public statistics, raw depth, shadow or HDR, or any validation errors.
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

## Reproduce

Run from the repository root with NumPy, an existing `MetallicRHITests`
executable and a new directory outside the checkout. The second command
verifies the sealed packages and recomputes the report without a GPU run.

```powershell
python -B Tools/Perf/VirtualShadowMapMarkTiles.py $output --exe $exe
python -B Tools/Perf/VirtualShadowMapMarkTiles.py $output
```

`MarkTiles.json` contains per-frame counts, the decision and separate process
times. The original experiment used renderer `0339dd0f`, Windows x64 Debug,
RTX 5070 Ti driver 621.01, core-only bindless preview and fixed cameras
without jitter. Both diagnostic processes passed Vulkan synchronization
validation with zero messages. The GPU was shared. Timings describe this
serialized preview only.
