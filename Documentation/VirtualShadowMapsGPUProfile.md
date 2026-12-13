# VSM GPU counter ABI

The shared [profiling header](../Source/Runtime/Render/Shadow/VirtualShadowMapProfiling.h)
defines the counter order and byte offsets. The [acceptance exporter](../tests/rhi/VirtualShadowMapAcceptanceTests.cpp)
publishes separate versions in `shadow.gpuWork` and `shadow.gpuBuildDiagnostics`.
Decode each table by its own version. The current writer emits v7 for both.

## Per-face layout

The public `Shadows.statistics` record always holds 32 unsigned 32-bit words
(128 B). With GPU work diagnostics enabled the private record appends workload
and Build counters as low/high pairs of unsigned 32-bit words. A counter's
value is `uint64(low) | (uint64(high) << 32)`. No padding separates the blocks.

| Version | Work counters | Work bytes | Build counters | Build bytes | Build start in words | Private bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 16 | 128 | 25 | 200 | 64 | 456 |
| v2 | 19 | 152 | 43 | 344 | 70 | 624 |
| v3 | 23 | 184 | 45 | 360 | 78 | 672 |
| v4 | 24 | 192 | 50 | 400 | 80 | 720 |
| v5 | 27 | 216 | 52 | 416 | 86 | 760 |
| v6 | 31 | 248 | 55 | 440 | 94 | 816 |
| v7 | 33 | 264 | 60 | 480 | 98 | 872 |

Rows pair like-numbered layouts for comparison. A v3 pair occupies
`32*4 + 23*8 + 360 = 672` B. A v7 pair occupies
`32*4 + 33*8 + 480 = 872` B. Build begins at byte 392 in v7. An optional
receiver coverage export adds 22 words per pixel after the counter blocks.
It does not change the two public counter buffer strides.

## Readback checks

The lights pass allocates six layers per light slot. Layer
`6 * lightIndex + face` has one record even for inactive faces. Readback
lengths are `capacity * 6 * workBytes` and `capacity * 6 * buildBytes`.
For example, two slots with the v7 pair require 3,168 B of workload and
5,760 B of Build data. The public statistics use another 1,536 B.

The [report reader](../Tools/Perf/VirtualShadowMapGPUProfile.py) checks
unique face identities, the capacity and statistics row counts when present,
counter names and per-frame totals. A case setting takes precedence over
the capture setting. Enabled work requires a complete set of frames,
including warmup. Disabled or historically absent counters are unavailable.
Only an enabled readback can demonstrate a measured zero.

The three Mark totals cannot distinguish receivers clustered in one tile
from the same number spread over many tiles. The [Mark tile measurements](VirtualShadowMapDirectionalMark.md)
use same-frame reversed-Z depth to recover 8×8 occupancy and check the
valid pixel count against each directional face's `markReceiverDispatches`.
The replay uses the existing v7 readback layout.

## Interpreting old captures

Work v1 covers Mark, Build, raster and projection. Work v2 appends the three
[adaptive ray counters](VirtualShadowMapAdaptiveRayCount.md), and v3 adds
four projection mapping counters. Build v1 includes the page-scan histogram.
Build v2 adds a parallel bitset histogram. Build v3 adds exact-triangle
bitset loads and hits while keeping both cluster histograms intact. See
[Build attribution](VirtualShadowMapBuildAttribution.md) for their units and
[profiling](VirtualShadowMapProfiling.md) for capture and validation commands.
