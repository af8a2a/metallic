# VSM adaptive ray counters

[Workload v2](VirtualShadowMapsGPUProfile.md) appends three counters to the
v1 prefix. The [SMRT loop](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang)
votes among participating lanes for the current light. It records an early
exit only when at least one iteration remains.

| Counter | Increment |
| --- | --- |
| `projectionAdaptiveLitReceivers` | One per receiver exiting after all lanes miss the first ray |
| `projectionAdaptiveUmbraReceivers` | One per receiver exiting after at least two blocked rays with no miss in the participating lanes |
| `projectionAdaptiveSavedRays` | Configured rays minus traced rays for each early exit |

With two configured rays, only a first-ray lit exit saves work. Each such
receiver saves one ray. The saved count equals the lit count and the umbra
exit count is zero. A blocked second ray uses the entire budget. A saved
ray count alone cannot establish a GPU time or quality improvement.

Workload v3 appends four more counters in order.

| Counter | Projection event |
| --- | --- |
| `projectionPageTableLoads` | Page-table read in a fine search or coarse fallback |
| `projectionMappingLoads` | Read of the derived mapping table |
| `projectionMappedAncestors` | Direct mapping to a coarser fine level, excluding self and coarse fallback |
| `projectionMappingSlowPaths` | Missing or rejected mapping requiring an ordinary search |

Projection counts exclude the reads and writes that construct the mapping.
In an older capture, leave counters introduced by later versions unavailable.
