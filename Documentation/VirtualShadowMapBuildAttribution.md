# VSM Build attribution

Use the [per-face ABI](VirtualShadowMapsGPUProfile.md#per-face-layout) to
locate the Build block. Its byte offset depends on the workload version.

Each completed cluster-level predicate records exactly one outcome and, for
scan paths, one observation in the selected histogram. Page-table loads and
bitset word loads have different units. The inactive histogram stays zero.

| Path | Observable |
| --- | --- |
| Page scan | Actual page-table loads, including a terminating hit |
| Cluster bitset | Actual 32-bit word loads, counting a word reused across rows once |
| Dirty-page hierarchy | Hierarchy queries with no linear-scan histogram entry |
| Exact triangle bitset | Separate word loads and enumerated page hits before receiver rejection or capacity overflow |

The two scan histograms use 16 bins from 0, 1, 2–3, 4–7 through 8,192–16,383
and 16,384 or more. Early exits without a scan count in bin zero. A cluster
crossing the perspective near plane expands to a full-level rectangle in
[ClusterCulling](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ClusterCulling.slang).
The final scan accounts for its loads and its hit or miss exactly once.
Historical early near-plane keeps retain their own outcome column.

The shared allocator computes fine-page prefixes only for faces with
missing fine pages. A coarse-only assignment uses its own rank. A cold
physical pool has no previous owner to evict. Check these invariants before
comparing diagnostic counters across timing modes.

Stage timings are inclusive. Build substage timings help attribute that
interval. Adding them to Build again would double-count GPU time.
