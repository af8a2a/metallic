# Path tracing shader compilation and pipeline creation

## Timing ledger (分层账本)

Use [MetallicShaderPipelineBench](../Source/Tools/ShaderPipelineBench.cpp)
for one fixed compute request and pipeline variant. The per-request
`summary[].timings` and the [process runner](../Tools/Perf/RunShaderPipelineLedger.py)
report the following fields in milliseconds. Each distribution includes
the count, minimum, median, nearest-rank p95 and maximum.

| Field | Source and interpretation |
| --- | --- |
| `compile_wall_ms` | Wall time around `ShaderRegistry::getShader`. Includes source validation, cache access and any compilation and publication. A hit still takes time. |
| `code_generation_ms` | Wall time for the compiler's `getEntryPointCode` phase within the request. |
| `compiler_reported_downstream_ms` | Per-invocation change in Slang's cumulative downstream counter. Overlaps code generation. |
| `native_create_ms` | RHI timer for the native compute creation call. Excludes shader module construction, cache-file I/O and the rest of pipeline setup. |

Never sum the overlapping compiler timers. A hit has no code generation,
downstream or postprocess observation. An SDK that supplies no timing
makes a cold ledger incomplete and the runner fails. Inspect
`postprocess_ms` separately using the [cleanup policy](ShaderDeadBranchCleanup.md).
`pipeline_wall_ms` covers the RHI pipeline call. The launcher also records
`process_wall_ms`, including device creation, report I/O and shutdown.
Application startup requires a separate application trace.

## Compare like requests

The current ACEScg catalog shares several path tracing source modules
through specialization. A request index alone cannot specify a PSO.
`--list` includes the inline root size and typed specialization constants
from the [native warmup registry](../Source/Runtime/Render/Core/NativeShaderWarmupRequests.h).
Choose `--compute-variant` by those values and keep the full request.
Variant zero is the first audited tuple. A compute entry without a registered
layout fails creation. Captured recipes keep their own layout and constants.

From the repository root, point `$bench` at an existing build of
`MetallicShaderPipelineBench.exe`. Recheck the index after a catalog change.

```powershell
& $bench --list --filter OpenPBRRayQueryPathTraceGuides.
python -B Tools/Perf/RunShaderPipelineLedger.py --executable $bench `
  --request-index 193 --compute-variant 0 --descriptor-mode mapped `
  --slang-optimization O1 --spirv-postprocess none --runs 3 `
  --driver-cache disabled --output-dir .cache/guides-mapped-disabled
```

Use a fresh output directory for each descriptor and driver setting.
The runner removes inherited `METALLIC_*` overrides from its child processes.
Omit `--driver-cache` for the default device. Explicit `enabled` and
`disabled` request the same diagnostic device feature chain and select the
Vulkan internal cache control. Devices without that capability reject the
diagnostic. OS file caches and other driver state can remain warm throughout.

Each round starts in a dedicated empty directory. The first process populates
both application caches. The two controls alternate order on successive rounds.

| Condition | Expected source behavior | Expected application pipeline behavior |
| --- | --- | --- |
| `cold` | Compile and persist the shader | Populate an initially missing cache file |
| `shader-hit` | Reuse the shader | Create a fresh in-memory pipeline cache |
| `shader-and-pso-loaded` | Reuse the shader | Reload the PSO file and require a metadata match |

In all three cases the RHI issues a native create. Check `native_cache_hit`
for Vulkan's application cache feedback. A metadata match alone cannot
prove native reuse. Missing feedback stays unknown. The runner rejects a
changed request, descriptor ABI, compiler policy, SPIR-V digest, PSO hash,
GPU, driver or cache condition. Recompute the distributions from each
`process.json` and `report.json` listed in `summary.json`. Keep the logs,
including failures, outside source control.

## Guides measurements on 2026-12-12

Windows x64 Debug, MSVC 14.52, RTX 5070 Ti, driver 621.01, Slang 2026.18.2,
O1, Vulkan SPIR-V target revision 1, validation disabled for timings. Other
GPU work was present. No clock lock or exclusive access was assumed.
Each table cell draws on three independent processes per condition,
54 processes overall. These are observations of this workload on one
machine. The benchmark does no dispatch or frame rendering.

The request was `Features/PathTracing/OpenPBRRayQueryPathTraceGuides`,
entry `openPbrRayQueryPathTraceGuidesMain`, with RTXCR, single sample,
trusted scene bytes 416 and a 24-byte inline root. Variant 0 sets
Bool32 constant ID 0 to 0 (SHaRC query off). Postprocessing was
`none` and measured 0 ms on every miss.

| Descriptor | SPIR-V bytes | Instructions | SPIR-V FNV-1a64 | PSO hash |
| --- | ---: | ---: | --- | --- |
| mapped | 2101744 | 136215 | `01ff109f81f52e0a` | `4031391262195902353` |
| native, 32/32-byte strides | 2737108 | 178856 | `ce585314d59439fa` | `13144145813015978190` |

Separate validation-enabled checks selected variants 0 and 1 in successive
processes. Within each descriptor mode the second request hit the shader
cache and created a distinct PSO with Bool32 ID 0 set to 1. Its hash was
`1799075855228312944` mapped and `15376461219983567599` native. All four
creations completed with zero validation errors. These checks are excluded
from the timing tables.

### Empty application caches and internal cache disabled

Raw observations in milliseconds, rounded to 0.001 ms.

| Descriptor | Round | Compiler wall | Code generation | SDK downstream | Native creation |
| --- | ---: | ---: | ---: | ---: | ---: |
| mapped | 1 | 5444.250 | 3488.007 | 2676.920 | 24095.454 |
| mapped | 2 | 6755.034 | 4665.786 | 3635.498 | 26332.287 |
| mapped | 3 | 5775.115 | 3799.781 | 2662.835 | 21731.547 |
| native | 1 | 5303.460 | 3216.467 | 2409.992 | 21102.892 |
| native | 2 | 5733.010 | 3483.762 | 2679.631 | 22834.632 |
| native | 3 | 5278.584 | 3217.950 | 2413.232 | 21764.993 |

| Descriptor | Metric | Median | Minimum | Maximum |
| --- | --- | ---: | ---: | ---: |
| mapped | `compile_wall_ms` | 5775.115 | 5444.250 | 6755.034 |
| mapped | `code_generation_ms` | 3799.781 | 3488.007 | 4665.786 |
| mapped | `compiler_reported_downstream_ms` | 2676.920 | 2662.835 | 3635.498 |
| mapped | `native_create_ms` | 24095.454 | 21731.547 | 26332.287 |
| native | `compile_wall_ms` | 5303.460 | 5278.584 | 5733.010 |
| native | `code_generation_ms` | 3217.950 | 3216.467 | 3483.762 |
| native | `compiler_reported_downstream_ms` | 2413.232 | 2409.992 | 2679.631 |
| native | `native_create_ms` | 21764.993 | 21102.892 | 22834.632 |

### Cache controls

Native creation in milliseconds, expressed as median [minimum, maximum].
Within each descriptor mode the SPIR-V and PSO hashes stayed constant
across all three driver conditions. Only the PSO-loaded column returned
positive application cache feedback, in all 18 of its processes.

| Descriptor | Driver control | Cold | Shader hit | Shader hit and PSO loaded |
| --- | --- | ---: | ---: | ---: |
| mapped | disabled | 24095.454 [21731.547, 26332.287] | 22036.854 [21415.948, 30077.172] | 7.790 [7.776, 20.227] |
| mapped | enabled | 73.355 [61.871, 74.214] | 73.565 [72.914, 75.450] | 7.805 [7.627, 8.031] |
| mapped | default | 77.143 [72.059, 20635.069] | 79.160 [62.276, 94.753] | 7.636 [7.450, 98.878] |
| native | disabled | 21764.993 [21102.892, 22834.632] | 22480.456 [21636.397, 24272.242] | 8.380 [8.355, 8.661] |
| native | enabled | 99.460 [78.704, 103.317] | 68.022 [64.636, 68.235] | 8.201 [7.998, 8.801] |
| native | default | 84.959 [79.640, 22337.236] | 75.141 [73.503, 93.736] | 10.137 [8.581, 10.262] |

With internal caching disabled, reusing SPIR-V reduced the median compiler
request to 445.403 ms mapped and 452.945 ms native. It left a 22-second
native creation step. The application PSO cache removed most of that cost
in these samples. On the default device the first creation took over
20 seconds in each mode even though the three-process medians were below
100 ms. Report the range and the control setting together. This run
establishes a baseline only, with no startup improvement or image
equivalence claim.

## What is reusable

The [compiler](../Source/Runtime/Render/Core/SlangCompiler.cpp) keeps a
thread-local global session for its standard library and takes deltas of
the SDK's cumulative counters. Ordinary misses create their own Slang
sessions. [Batch warmup](../Source/Runtime/Render/Core/SlangWarmupBatch.inc)
can share a session within a compatible root-module group. Source snapshots,
cached SPIR-V, Vulkan cache files and driver state have separate lifetimes.
The runner starts a new process for each observation, so process-local
sessions cannot explain a disk hit.

The [historical encapsulation study](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/PathTracingShaderEncapsulation.md)
used an earlier shader and compiler configuration. Its large fused module
and timings are historical context. The current single-sample request uses
a different specialization policy. Do not divide those timings by the
current measurements to claim an improvement.

## Link-time providers and persistent module IR cache

[ShaderRequest](../Source/Runtime/Render/Core/ShaderRequests.h) (`ShaderLinkProvider`) and
[SlangShaderDesc](../Source/Runtime/Render/Core/SlangCompilerApi.h) (`SlangLinkProviderDesc`)
accept ordered `linkProviders` composed alongside the primary module and entry point before
linking. File-backed providers identify a module resolved on the session's search paths;
in-memory providers carry source text, an optional virtual path, and a 64-bit FNV-1a
`contentHash` verified at the compiler boundary (mismatched hashes, duplicate names, or
empty payloads fail with `Error::InvalidArgument`). Requests with empty `linkProviders`
preserve existing SPIR-V cache identities unchanged.

Opting into `SlangShaderCacheOptions::enableModuleIRCache = true` (with disk caching enabled)
persists serialized Slang binary module IR (`MTLIR001` envelopes in
[SlangModuleIRCache.h](../Source/Runtime/Render/Core/SlangModuleIRCache.h)) under
`<cacheDirectory>/ir` or `moduleIRCacheDirectory`:

- **Cache key**: covers SDK version (`SLANG_VERSION_NUMERIC` + build tag), target ID/revision/profile,
  working color space, optimization/debug/downstream options, descriptor ABI (mapped vs native +
  resource/sampler strides), ordered search paths, ordered capabilities, ordered macros, module name,
  and in-memory provider byte size + `contentHash`.
- **Freshness and transitive dependencies**: file-backed and in-memory provider transitive
  dependencies are collected and merged with the primary module's dependencies into the V3
  `ShaderNamespaceProof` and hot-reload tracker. Reloading a cached `.mtlir` entry validates the
  envelope checksum, producer seal, V3 namespace/source proof (including negative lookups), and
  Slang's `ISession::isBinaryModuleUpToDate` for file-backed modules before calling
  `loadModuleFromIRBlob`. Corrupted or stale entries fall back to fresh source compilation in a
  clean session.
- **Preparation vs relink accounting**: `ShaderCompileMetrics` reports `moduleIRLoadTimeNanoseconds`,
  `moduleIRSerializeTimeNanoseconds`, `moduleIRCacheHits`, and `moduleIRCacheMisses` separately from
  `moduleLoadTimeNanoseconds`, `entryPointCompositionTimeNanoseconds`, `linkTimeNanoseconds`, and
  `codeGenerationTimeNanoseconds`.
- **Verification**: [`ShaderModuleIRCache.*`](../tests/editor/ShaderWarmupBatchTests.cpp) checks
  request ownership/validation, codec rejection, consumer IR reuse across in-memory and file-backed
  providers with bit-exact SPIR-V parity against fresh no-cache compiles, invalidation on provider
  edits, consumer/provider transitive dependency edits, macro/ABI changes, and corrupted `.mtlir`
  recovery.

Default production shader requests keep `enableModuleIRCache = false` and
`METALLIC_SPIRV_POSTPROCESS = none` (see [cleanup policy](ShaderDeadBranchCleanup.md)), leaving
production SPIR-V output unchanged. Keep any future production cold-start optimization tied to
end-to-end preparation + relink timings and same-workload rendered linear HDR and guide equivalence.
