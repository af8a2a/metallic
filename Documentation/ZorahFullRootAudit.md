# Zorah Full root cut and first frame

The available Full asset was already a revision 4 cache. The September 2026 figure from [issue 23](https://github.com/af8a2a/metallic/issues/23) is a historical reference. There was no revision 2 binary for a controlled cook-only comparison. Revision 4 includes the earlier root reduction and shares geometry across material variants.

## What occupies the geometry pool

Use the Full sample's compact shading layout and round **each unique terminal page** up to the 256-byte storage alignment. Repeated instances and material variants reference the same geometry. CLAS has its own pool. The sample keeps the 3,758,096,384-byte geometry budget, a 1.5 px LOD threshold, all terminal branches and CLAS readiness.

| Input and layout | Root geometry bytes | Root pages | Root clusters | Available for refinement |
| --- | ---: | ---: | ---: | ---: |
| Historical first frame | 3,173,527,552 | unknown | unknown | 584,568,832 |
| Existing V4, default noncompact inspection | 3,327,271,168 | 32,699 | 695,568 | 430,825,216 |
| Existing V4, Full sample layout | 1,894,538,496 | 32,699 | 695,568 | 1,863,557,888 |
| Independently rebuilt V4, Full sample layout | 1,894,538,496 | 32,699 | 695,568 | 1,863,557,888 |

The compact first frame uses 40.30% fewer geometry bytes than the historical reference. Comparing the two layouts on the **same** existing asset accounts for 1,432,732,672 bytes. The historical comparison includes layout and cook changes and cannot isolate either one's contribution.

There are 5,408 unique geometries, 43,068 instances and 1,630,979,739 source triangles after deduplication. The terminal cut holds 35,986,070 triangles. Counting each instance separately would give 279,444 terminal groups and 5,791,334 clusters. LOD0 terminals account for 572,927,744 bytes. Terminals below a primitive's maximum LOD account for 1,524,545,024 bytes. These two measures overlap.

## Where to look next

Assign each geometry to the complete sorted set of materials used by its instances. This charges the 40,034,816 bytes shared by 178 geometries once. The two largest sets together account for 30.24% of root geometry.

| Material set | Unique geometries | Root pages | Aligned bytes |
| --- | ---: | ---: | ---: |
| 241, courtyard placeholder | 39 | 7,559 | 340,431,616 |
| 416, dark grey marble | 12 | 3,039 | 232,507,136 |
| 276, courtyard stairs | 9 | 1,038 | 71,597,568 |
| 439, platform stairs | 10 | 802 | 59,127,296 |
| 0, leaves | 1,121 | 1,269 | 55,410,688 |

The largest individual primitives are courtyard cylinder 022 (source 5046, 101,397,248 bytes), cylinder 007 (3013, 101,336,576 bytes) and stairs module 05 (452, 71,096,576 bytes). Investigate these before extrapolating from a dome or window probe.

The two raw cook logs account for all 32,699 terminal groups. Simplification produced no reduction in 30,391 cases. Another 2,308 ended as one cluster. None produced an empty simplification result. The three largest primitives above account for 5,617 no-reduction groups. A stop does not identify the specific seam or error constraint that prevented reduction.

Use `rootCutAudit.primitivesByRootBytes` from the compact inspection, `lodStopAudit.primitivesByRootBytes` from the verifier and `rootFootprint.materialSetsByRootBytes` for the 1,444 disjoint material sets. Match by primitive ID. Do not apply the material on a representative primitive to all instances.

## Reproduction

Use a new output directory with sufficient space. Keep the source and installed cache read-only. Run the following from the checkout root in PowerShell with `$cook` set to the optimized V4 MetallicMeshletCook executable, `$source` to the absolute Full glTF path and `$out` to a fresh directory.

```powershell
$original = "$source.meshstream.bin"
$rebuilt = "$out/Full.v4.meshstream.bin"
& $cook --inspect --source $source --output $original --report "$out/prior.json" --compact-shading --validate-payloads
& $cook --source $source --output $rebuilt --report "$out/cook.json" --workers 4 --compression reference --lod-diagnostics --memory-mib 8192 --checkpoint-interval 64
& $cook --inspect --source $source --output $rebuilt --report "$out/rebuilt.json" --compact-shading --validate-payloads
python -B Tools/VerifyZorahFullCook.py --source $source --manifest "$out/rebuilt.json" --reference-cache $original --lod-events "$out/cook.json.events.jsonl" --output "$out/verified.json"
```

Check each exit code. For a restart from a durable checkpoint after an interruption, use a fresh report name and repeat `--lod-events` in chronological order. A replay must agree on identity, geometry, payload size and every LOD diagnostic before the verifier counts it once. Per-invocation time and memory may change. Missing, reordered or inconsistent geometry fails verification. The verifier checks glTF metadata and cook evidence. The native tool performs the actual payload decode.

### Measured rebuild cost

A four-worker optimized cook with the reference codec took 143 s for the first 32 geometries, at least 955 s of work before interruption and 3,752 s after resuming. Total observed execution was about 81 minutes, excluding the interruption and offline inspections. The restart replayed 37 completions (1122–1158) after the last checkpoint. The first log supplied 1,158 records and the second added 4,250. The last invocation peaked at 3,437,916,160 bytes of process commit.

A late 40-second sample recorded 53,874,540,324 output bytes, a 440,067,860-byte checkpoint and 62,792,360,762 bytes of meshopt intermediates, 117,106,968,946 bytes in all. This sampled lower bound excludes source assets and the prior cache. Plan for more than the sample to cover the final writes. Temporary decode storage and the partial checkpoint disappeared on completion.

Both 54,921,584,816-byte files have SHA-256 `ddffaf7fee0364cb34215fba31d24a83da55206e95e776cbbb3a5b3a7f52ab3f`. Both inspections decoded all 1,463,564 pages and agreed on the complete root audit. Validating the rebuilt payloads took another 484 seconds. No installed asset was replaced.

## Real assets and GPU checks

The RHI harness loads the checkout's sample graphs, shaders and environment. An external asset root points at the directory containing both MiniZorah and ZorahFull. Set `$tests` to the built MetallicRHITests executable. Use a fresh evidence directory for each invocation.

```powershell
$env:METALLIC_ZORAH_ASSET_ROOT = Split-Path (Split-Path $source)
$env:METALLIC_TEST_ZORAH_FULL = '1'
$env:METALLIC_ZORAH_FULL_CACHE = $rebuilt
$env:METALLIC_SLANG_DESCRIPTOR_MODE = 'mapped'
& $tests --rhi-validation --rhi-bindless --output-dir "$out/switch" '--gtest_filter=*.zorah_full_first_frame'
if ($LASTEXITCODE) { throw "Full scene switch failed" }
$env:METALLIC_ZORAH_FULL_CYCLES = '1'
foreach ($mode in 'static','predictive') {
    $env:METALLIC_ZORAH_FULL_ROUTE = $mode
    & $tests --rhi-validation --rhi-bindless --output-dir "$out/$mode" '--gtest_filter=*.zorah_full_first_frame'
    if ($LASTEXITCODE) { throw "Route failed for $mode" }
}
```

In a fresh shell with no other Full test overrides, the default test switches from Mini to Full twice. Cycle 0 uses a standalone asset and cycle 1 uses the world binding. Each runs for 120 frames after first readiness and checks that the stream retires before re-entry. The first-ready capture is the actual frame that satisfied the readiness check. It precedes meshlet visualization and debug re-rendering.

The x64 Debug run on an RTX 5070 Ti with Vulkan validation confirmed the runtime opened the independently rebuilt cache in both cycles. Each first frame completed 65,398 of 65,398 steps, one geometry and one CLAS step per root page. Both reported 1,894,538,496 geometry bytes, 717,432,320 CLAS bytes, 32,699 resident CLAS pages and 695,568 CLAS clusters. The fallback build released 60,859,616 bytes of workspace. Both cycles preserved all 110 MASK images with a maximum dimension of 512.

| Binding | First ready (s) | Geometry after 120 more frames (bytes) | Load failures / allocation failures / request overflows | Stream retired |
| --- | ---: | ---: | --- | --- |
| Asset | 94.09 | 3,036,677,376 | 0 / 0 / 0 | Yes |
| World | 77.07 | 3,037,027,584 | 0 / 0 / 0 | Yes |

Each 960×540 first-ready RGB image exactly matched its corresponding capture from the existing V4 file. Root geometry has visibly less detail than the refined view. The asynchronous frame-121 captures differed at 853 and 7,767 pixels respectively. Mean absolute RGB differences were 0.0036 and 0.0601 on an 8-bit scale with maximum channel errors of 86 and 179. The residency at frame 121 also differed. These observations do not establish deterministic refinement.

An earlier existing-cache trial hit a WDDM allocation denial during the second load. A preliminary prediction trial also logged a denied CLAS growth request. Both were excluded from the measurements. The final switching run kept the device budget policy enabled throughout.

The separate geometry suite passed 17 cases including exact duplicates, normalized short normals, UV and tangent seams, revision mismatch, checkpoint restart and resident source comparison. Z4 compared eight real probes in both mapped and native modes. Both reports matched. Of 32 views per mode, 29 have numerical comparisons. The existing thresholds accepted 14 outlier pixels in aggregate. Glass and Blend final lighting and Unlit mapped normals are diagnostic-only views. These probes check the shared cook and shading path independently of the Full cache.

## Fixed route

Each mode uses the same 360 poses, including both endpoints, with a six-unit move and turns through ±65 degrees. The view stays bound to one graph and stream generation. Static mode retains the expanded-frustum prefetch policy. Predictive mode also enables camera extrapolation. The headless test keeps the authored 1920×1080 render extent, a 960×540 output, no temporal jitter and no DLSS. Wall times include validation and synchronous preview completion. Each mode has one run. These numbers cannot establish interactive speed or a timing regression.

| Metric | Static | Predictive |
| --- | ---: | ---: |
| Frames with uploads / 360 | 345 | 346 |
| Uploads / evictions | 45,069 / 32,329 | 45,094 / 32,353 |
| Resident geometry minimum (bytes) | 3,060,993,024 | 3,060,313,856 |
| Resident geometry peak (bytes) | 3,739,826,176 | 3,738,721,024 |
| Tracked device-local peak (bytes) | 9,730,490,480 | 9,730,490,480 |
| Heap usage peak (bytes) | 10,229,153,792 | 10,229,153,792 |
| Page load failures / request overflows | 0 / 0 | 0 / 0 |
| Demand queue deferrals | 989,625 | 1,024,852 |
| Geometry deferrals due to fragmentation | 89 | 78 |
| Longest run of frames with geometry deferrals | 63 | 39 |
| CLAS rejected pages | 23 | 49 |
| Prefetch blocked by memory only / queue only / both | 26 / 228 / 106 | 26 / 241 / 93 |
| Frames with an active forecast | 0 | 0 |
| Source frames with a GPU quota / total quota | 25 / 5,341 | 25 / 5,176 |
| GPU prefetch attempts / dropped / issued | 0 / 0 / 0 | 0 / 0 / 0 |
| Groups blocked on their own page, summed over source frames | 3,520,222 | 3,557,772 |
| Catch-up clusters selected, summed over source frames | 1,448,277 | 1,455,249 |
| Wall time p50 / p95 / p99 (ms) | 123.951 / 147.696 / 156.158 | 123.699 / 146.693 / 152.620 |
| Maximum wall time (ms), pose 0 | 4,733.139 | 4,736.169 |

CPU counters cover 360 observations per mode. The GPU rows use one feedback sample per stream generation and source frame. Match the feedback frame to the frame that submitted the pose. Exclude pre-route feedback and compare the 359 common poses, 0 through 358. Pose 359 has no returned feedback inside the route. A group can be counted on multiple frames.

The geometry allocator reported enough bytes in aggregate but no suitable contiguous range for every deferred allocation. Neither the page count nor the byte limit caused a deferral. Storage, eviction scheduling and address range failures were all zero. Geometry stayed resident and uploads continued under pressure. The longest intervals without uploads were 15 and 14 frames respectively. CLAS rejections are accounted for separately.

At least one CPU prefetch gate was closed at every pose. In both runs, all 25 source frames with GPU quota had the memory watermark gate closed and the queue gate open. The route therefore provides no evidence of a predictive prefetch benefit. The remaining work in [issue 22](https://github.com/af8a2a/metallic/issues/22) includes finding a usable prefetch window under demand pressure. The measurements above leave the production budget and admission policy unchanged.

## Follow-up on predictive prefetch

The fixed-route table above predates the change in [issue 22](https://github.com/af8a2a/metallic/issues/22). That run used a 32 MiB reserve for both reclaim pressure and speculative admission. It also required space for the **largest** device payload before dispatching any lookahead work. Full has many smaller nonterminal pages. A split free range can therefore support useful work even when it cannot hold the largest page.

The runtime now computes the smallest nonterminal payload alongside the largest device payload. Discovery tests the former. The allocator still checks each candidate at its actual aligned size after admitting demand. Scheduled frees remain unavailable. A prefetch can neither force an eviction nor bypass the upload queue limit.

With adaptive retention, the reclaim target stays at 64 MiB and pressure starts at 32 MiB on Full. Speculation reserves one upload batch per queued frame, capped at the original pressure threshold. The batch accounts for an oversized first page. An unbounded upload limit keeps the original threshold. Three queued frames with 8 MiB per frame reserve 24 MiB on this sample. The geometry pool remains 3.5 GiB.

### Reproduce the two workloads

Use the RHI environment from the first-frame instructions above. These runs load Full directly. Set `$out` to a new evidence directory. The default 120 post-ready frames and the debug captures run in both workloads. The second workload then holds the starting camera for another 180 unmeasured frames before following the same 360 poses.

```powershell
$env:METALLIC_ZORAH_FULL_SKIP_MINI = '1'
$env:METALLIC_ZORAH_FULL_CYCLES = '1'
foreach ($warmup in 0,180) {
    $env:METALLIC_ZORAH_FULL_ROUTE_WARMUP_FRAMES = "$warmup"
    foreach ($mode in 'static','predictive') {
        $env:METALLIC_ZORAH_FULL_ROUTE = $mode
        & $tests --rhi-validation --rhi-bindless --output-dir "$out/$warmup-$mode" '--gtest_filter=*.zorah_full_first_frame'
        if ($LASTEXITCODE) { throw "Full route failed for $warmup $mode" }
    }
    python -B Tools/CompareZorahFullPrefetch.py "$out/$warmup-static/ZorahFullFirstFrame.json" "$out/$warmup-predictive/ZorahFullFirstFrame.json"
    if ($LASTEXITCODE) { throw "Full comparison failed for $warmup" }
}
```

The comparator matches GPU feedback by generation and source frame within each run, then intersects poses across runs. It uses the **source** pose's forecast flag and memory gate. Attempts minus drops gives requests actually issued. CPU admissions and uses are changes in cumulative counts after pose 0. A use can include a queued page promoted to demand. Compare modes with the same warmup and inspect the runtime logs for device allocation denials before drawing conclusions.

### A confirmed motion interval

On the RTX 5070 Ti with Vulkan validation and mapped descriptors, a direct Full run with the extra 180 frames issued 2,713 requests under an active forecast on source poses **105–122**. At the beginning of motion the cumulative admission and use counters were both zero. By pose 123, 195 speculative pages had been admitted. By pose 140, 111 had been used or promoted. No more pages were admitted speculatively until the camera had stopped. The most free geometry space at any moving pose with an open upload queue was 27.11 MiB. The old 32 MiB admission floor would have excluded every such observation.

Across the 359 returned source poses, 29,279 slots were available from the queue, 20,526 were blocked by memory and 8,753 requests were issued. The last number includes 6,040 requests after motion. There were 7,803 CPU memory deferrals and 61 CPU queue deferrals. These are separate stages and do not form a partition of GPU requests. Page load failures and request overflows were zero. All 124 geometry allocation deferrals were due to fragmentation.

The workload had 1,112,661 own-page blocked group-frames and 842,844 catch-up clusters. Wall time p95 and p99 were 178.802 and 194.472 ms. Tracked local memory peaked at 9,772,508,448 bytes and heap usage at 10,274,963,456 bytes. This one run demonstrates activation. A comparison against the earlier table would mix different initial residency, scene switching and background GPU activity. When the upload queue stays full throughout motion, prediction still yields to demand.
