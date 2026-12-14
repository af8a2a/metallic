# Nsight Graphics Headless Source/IL Export Research

- **Date**: 2026-12-15 (supersedes the 2026-09-24 Nsight `2026.3.1` static survey archived before commit `cd88676e`)
- **Host & Toolchain**: Windows 11 (`24H2`, build `10.0.26100`), Intel Core Ultra 5 245KF, NVIDIA GeForce RTX 5060 (`GB206`, driver `621.01`), interactive desktop Session `1` (`WinSta0\Default`), Medium integrity (`S-1-16-8192`)
- **Nsight Graphics**: `2026.4.0.0 (build 39228586) (public-release)` (`C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.0`), installed `NsightGraphicsSDK` versions `0.8.0` and `0.9.2`
- **Audit Tooling**: [NsightHeadlessExportAudit.py](../Tools/Perf/NsightHeadlessExportAudit.py) (reusing Medium-integrity staging from [NsightCaptureStaging.py](../Tools/Perf/NsightCaptureStaging.py) and offline native CSV parsing from [NsightSource.py](../Tools/Perf/NsightSource.py) / [NsightShaderCsv.py](../Tools/Perf/NsightShaderCsv.py)), unit-tested in [TestNsightHeadlessExportAudit.py](../tests/perf/TestNsightHeadlessExportAudit.py)

## Conclusion

Runtime execution of the bounded GPU Trace experiment on **Nsight Graphics `2026.4.0.0` (RTX 5060 / driver `621.01`)** confirms the split across the three pipeline stages:

1. **Collect (`verified`)**: Bounded non-interactive `.ngfx-gputrace` capture via `ngfx.exe` + NGFX SDK start/stop with `SlangShaderDebugMode::CaptureSymbols` (`O1`), `--real-time-shader-profiler`, and all shader pipeline/binding/debug-info collection switches active succeeded cleanly (`exit 0`, zero Nsight GUI processes).
2. **Metrics Export (`verified`)**: `ngfx.exe --auto-export` produced frame, event, regime, and repro metrics tables (`FRAME.xls`, `GPUTRACE_FRAME.xls`, `D3DPERF_EVENTS.xls`, `GPUTRACE_REGIMES.xls`, `REPRO_INFO.xls`) without manual clicks or Nsight GUI processes.
3. **Headless Source/IL CSV Export (`blocked`)**: Even with `--real-time-shader-profiler` and every shader pipeline/binding/debug-info collection option confirmed enabled in `REPRO_INFO.xls`, `--auto-export` emitted **metrics tables only (`verdict: "metrics-only"`)** — containing zero shader module identities, zero Source/IL lines, zero per-line self samples, and zero per-line stall categories. Neither the installed `2026.4.0.0` CLI binaries (`ngfx.exe`, `ngfx-capture.exe`, `ngfx-replay.exe`, `ngfx-rpc.exe`, newly shipped `ngfx-mcp.exe`) nor the public `NsightGraphicsSDK` (`0.8.0` / `0.9.2`) headers expose a supported offline Source/IL CSV export API.
4. **Offline Query (`supported-unverified`)**: [NsightSource.py](../Tools/Perf/NsightSource.py) and [NsightShaderCsv.py](../Tools/Perf/NsightShaderCsv.py) parse supplied Source/IL CSV exports offline without Nsight UI, verified by `MetallicNsightSourceTests` and `MetallicNativeNsightSourceTests`.

Accordingly, strict no-UI Source/IL CSV generation remains **`blocked`** on an upstream NVIDIA capability gap. Any interactive UI export adapter remains explicitly tagged as dependent on an interactive desktop and Nsight GUI, and must not be wrapped or marketed as headless automation. Reverse engineering `.ngfx-gputrace` archives or undocumented `ngfx-rpc.exe` / `ngfx-mcp.exe` protocols is not adopted as a milestone dependency.

---

## Capability Matrix (Collect / Export / Query)

Capabilities use the four-state vocabulary defined in [PerfCapabilities.md](PerfCapabilities.md) (`verified`, `supported-unverified`, `unsupported`, `blocked`) and record the three headless properties independently:

- **No manual click**: End-to-end command runs without interactive user clicks.
- **No Nsight GUI process**: Zero Nsight GUI processes (`ngfx-ui.exe` / `nsight-gfx.exe`) and zero visible Nsight top-level windows observed.
- **No interactive desktop**: Verified in a non-interactive desktop session (e.g. Windows Session `0` / headless CI service without `WinSta0`). Hidden windows or zero GUI spawns inside `WinSta0` do **not** establish this property.

| Stage | Capability | Status | No manual click | No Nsight GUI process | No interactive desktop | Evidence / Constraint |
| --- | --- | --- | --- | --- | --- | --- |
| **Collect** | Bounded GPU Trace (`ngfx.exe` + NGFX SDK + `CaptureSymbols` + `--real-time-shader-profiler`) | `verified` | Yes | Yes | No (`WinSta0\Default`, Session `1`) | 16-frame `OpenPBRDeferred` trace archived (`5,523,421 B`, `sdkTrace.complete=true`, Medium integrity). |
| **Export** | GPU Trace metrics tables (`ngfx.exe --auto-export`) | `verified` | Yes | Yes | No (`WinSta0\Default`, Session `1`) | Emitted 5 metrics/repro `.xls` TSV tables + `ReportGeneratorTags.txt` (`verdict: "metrics-only"`). |
| **Export** | Headless Source/IL CSV export (archived trace + shader/range -> Source/IL CSV) | `blocked` | No | No | No | `--auto-export` emitted metrics only; no public CLI flag or `NsightGraphicsSDK` (`0.8.0`/`0.9.2`) API found. Closed with NVIDIA vendor checklist below. |
| **Export** | Interactive Nsight UI Shader Profiler CSV export (historical M0/M1 workflow) | `supported-unverified` | No | No | No | Depends on interactive desktop + Nsight GUI clicks; explicitly excluded from headless claims. |
| **Query** | Offline Source/IL CSV normalization & hotspot/context query ([NsightSource.py](../Tools/Perf/NsightSource.py)) | `supported-unverified` | Yes | Yes | Yes | Pure Python stdlib; `MetallicNsightSourceTests` + `MetallicNativeNsightSourceTests` pass offline with no Nsight install or UI. |

### Alignment with `metallicctl perf capabilities`

The live engine debug service in [DebugCore.cpp](../Source/Runtime/Debug/DebugCore.cpp#L18-L57) (`metallicctl --pid <PID> --json perf capabilities`, documented in [PerfCapabilities.md](PerfCapabilities.md)) already enforces this exact separation and keeps every live Nsight export capability in **`blocked`** state with explicit reasons:

| `perf.capabilities` ID | `status` | `provider` | `tool` / `repositoryScript` | Reported `reason` ([DebugCore.cpp](../Source/Runtime/Debug/DebugCore.cpp#L32-L43)) |
| --- | --- | --- | --- | --- |
| `graphics_capture` | `blocked` | `external` | `NVIDIA Nsight Graphics` | `No live Nsight capture or replay has been verified by this service.` |
| `gpu_trace_metrics_export` | `blocked` | `external` | `NVIDIA Nsight Graphics` | `No GPU Trace metrics export has been verified by this service.` |
| `shader_summary_export` | `blocked` | `external` | `NVIDIA Nsight Graphics` | `No Shader Summary export has been verified by this service.` |
| `source_hotspots` | `blocked` | `external` | `NVIDIA Nsight Graphics` | `A live Source/IL export and its shader selection have not been verified by this service.` |
| `dependencies` | `blocked` | `external` | `NVIDIA Nsight Graphics` | `Instruction dependency view and export availability have not been established for this installation.` |
| `full_disassembly` | `blocked` | `external` | `NVIDIA Nsight Graphics` | `Native disassembly availability for this installation and shader has not been established.` |
| `native_source_csv_parse` | `supported-unverified` | `repository-script` | `Tools/Perf/NsightSource.py` | `The offline parser accepts supplied Source/IL exports; this does not establish live export or shader binding.` |

Verified on `E:\metallic\build-ci` via `ctest --test-dir E:\metallic\build-ci -R '^MetallicDebugTests$' --output-on-failure` (**1/1 PASSED**, `0.08 s`), exercising `DebugCore.PerfCapabilitiesKeepsLiveVerificationSeparateFromRepositorySupport` ([DebugCoreTests.cpp](../tests/debug/DebugCoreTests.cpp#L258-L297)) and named-pipe round-trip `DebugTransport.RoundTripSessionAndShutdown` ([DebugCoreTests.cpp](../tests/debug/DebugCoreTests.cpp#L592-L616)). Callers can also validate any live `metallicctl --pid <PID> --json perf capabilities` output with `NsightHeadlessExportAudit.py check-perf-capabilities`.

---

## Experiment 1: Nsight `2026.4.0.0` CLI & SDK Installation Probe

Probed automatically via [NsightHeadlessExportAudit.py](../Tools/Perf/NsightHeadlessExportAudit.py) (`probe-install`) into an external temporary evidence directory (`$env:TEMP\issue67-nsight-audit\install-probe`, removed after verification; never stored in source control).

- `ngfx.exe` SHA-256: `06cb3de80dc60d5f0f7e3aafef1bd2527e317ded5e23e9c0890fdcae2e5cb120`
- `ngfx-replay.exe` SHA-256: `f72332c03745418600a923b6572e84b50290df8828cddf69f2b5c3efbc976d39`

| Binary | Invocation | Exit code | Output bytes | Help log SHA-256 (prefix) | Flags | Candidate offline Source/IL export flags |
| --- | --- | --- | --- | --- | --- | --- |
| `ngfx.exe` | `--help-all` | `1` *(prints full help)* | `24,664` | `e87cdd7eeeec` | `70` | `[]` |
| `ngfx-capture.exe` | `--help` | `0` | `9,646` | `482a7a433efc` | `63` | `[]` |
| `ngfx-replay.exe` | `--help` | `0` | `10,929` | `13487c234ba8` | `81` | `[]` |
| `ngfx-rpc.exe` | `--help` | `0` | `1,066` | `9087dc6d75f3` | `10` | `[]` |
| `ngfx-mcp.exe` *(new in `2026.4.0`)* | `--help` | `0` | `1,677` | `614fab0a1fbf` | `11` (`--debug-log*` only) | `[]` |

Key findings from `2026.4.0.0` help & SDK headers:

- **`ngfx.exe --help-all`** confirms `--auto-export`, `--real-time-shader-profiler`, `--pc-samples-per-pm-interval-per-sm`, and `--per-arch-config-path`. Shader collection switches are **enabled by default** and opt-out via `--disable-collect-shader-pipelines`, `--disable-collect-external-shader-debug-info`, `--disable-trace-shader-bindings`, and `--disable-force-recompile-cached-vk-shader-stage-modules` (none of which were passed, and `NsightHeadlessExportAudit.py` explicitly rejects disabling flags). No CLI option exists to export Source/IL CSV from a trace.
- **`ngfx-mcp.exe`** is newly shipped in `2026.4.0`, but its `--help` lists only 11 `--debug-log*` logging switches (`hasAutoExport=false`, `hasRealTimeShaderProfiler=false`, zero documented offline Source/IL export CLI flags).
- **`NsightGraphicsSDK` (`0.8.0`, `0.9.2`)**: Public headers expose collection configuration (`collectShaderInfo`, `collectExternalShaderDebugInfo`, `traceShaderBindings`) and trace path queries (`NGFX_GPUTrace_GetTraceFileCount`, `GetTraceFilePath`, `WaitForTraceFilePath`), with `sdkOfflineSourceIlApiFound = false` — no public API to read or export Source/IL PC-sampling tables.

---

## Experiment 2: Bounded GPU Trace Archive, Logs, Processes & Windows

### Workload & Command

Executed against `E:\metallic\build-ci\tests\MetallicRHITestsMaterial.exe` staged via pure byte-copy into a fresh Medium-integrity directory (`NsightCaptureStaging.py`) and writing all outputs to an external temporary directory (`$env:TEMP\issue67-nsight-audit`, rejected if inside the repository tree):

```powershell
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/NsightHeadlessExportAudit.py run `
  --exe E:\metallic\build-ci\tests\MetallicRHITestsMaterial.exe `
  --output $env:TEMP\issue67-nsight-audit `
  --case-id OpenPBRDeferred `
  --architecture "Blackwell GB20x" `
  --metric-set-name "Top-Level Triage" `
  --clocks unaltered `
  --frames 16 --warmup-frames 10 --timing-frames 4 --trace-frame 8 `
  --max-duration-ms 5000 --trace-timeout 180 --timeout 360
```

Effective `ngfx.exe` invocation recorded in `CaptureManifest.json`:

- Target: staged Medium `MetallicRHITestsMaterial.exe --gtest_filter=*material_phase0_baseline* --rhi-no-validation --rhi-no-html-report --output-dir <tmp>\app`
- `ngfx.exe` flags: `--activity "GPU Trace Profiler" --verbose --start-with-ngfx-sdk --stop-with-ngfx-sdk --max-duration-ms 5000 --architecture "Blackwell GB20x" --metric-set-name "Top-Level Triage" --set-gpu-clocks unaltered --auto-export --trace-timeout 180 --real-time-shader-profiler`
- Workload receipt ([MaterialBaselineTests.cpp](../tests/rhi/MaterialBaselineTests.cpp#L349-L370)): `exitCode = 0`, `durationSeconds = 36.7642`, `staged = true`, `shaderDebugMode = "capture"`, `shaderOptimization = "O1"`, `sdkTrace = { complete: true, frame: 8, frames: 1 }`.

### Archived Logs, Receipts, Trace & Exported Files

All files were written exclusively under `$env:TEMP\issue67-nsight-audit` (and deleted after verification — zero files written into source control):

| Artifact (relative to external evidence root) | Role | Size (bytes) | SHA-256 | Notes |
| --- | --- | ---: | --- | --- |
| `nsight/stdout.log` | CLI log | `91,790` | `8bb8767be90460e47e5436929608b8d15545a5e3dba1e14ed2de8a137111aeb4` | Full `ngfx.exe --verbose` + GTest stdout |
| `nsight/stderr.log` | CLI log | `0` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | Clean empty stderr |
| `app/MaterialBaseline.json` | Workload receipt | `206,502` | `5d6fb6154235c468549f712cfa324b2b01b23dddd6554109a7f4806f1d30b691` | Confirms `shaderDebugMode="capture"`, `O1`, `sdkTrace.complete=true` |
| `nsight/CaptureManifest.json` | Staging manifest | `17,606` | `0b1fa51de28979b3b00b9ee9610225d3110d6f4de82bda934528b906e49ec527` | Confirms Medium integrity & SHA-256 binary parity |
| `nsight/capture/MetallicRHITestsMaterial_2026_12_15_01_08_13.ngfx-gputrace` | Standalone GPU Trace | `5,523,421` | `babd33042a6a826a07281b76f643f3a281803358b35c05715ae233811e4ef515` | Non-empty standalone `.ngfx-gputrace` archive |
| `nsight/capture/BASE_UNLOCKED/D3DPERF_EVENTS.xls` | Exported metrics | `3,496` | `476fd84eb8304a64...` | TSV, `62` rows × `2` cols (`event_text`, `time_ms`), range scope |
| `nsight/capture/BASE_UNLOCKED/FRAME.xls` | Exported metrics | `23` | `0c83aee0b762a469...` | TSV, `1` row × `2` cols (`GPU frame time`, `0.951456`), frame scope |
| `nsight/capture/BASE_UNLOCKED/GPUTRACE_FRAME.xls` | Exported metrics | `54,140` | `9c22b7376e02db54...` | TSV, `696` rows × `2` cols, frame-level counters |
| `nsight/capture/BASE_UNLOCKED/GPUTRACE_REGIMES.xls` | Exported metrics | `215,811` | `fc0977b452ffa6e3...` | TSV, `62` rows × `697` cols (`flattened_event_name`, ...; `44` range-level stall columns) |
| `nsight/capture/BASE_UNLOCKED/REPRO_INFO.xls` | Exported metadata | `1,844` | `8f7ee6d86234511b...` | TSV, `42` rows × `2` cols confirming all collection flags ON |
| `nsight/capture/ReportGeneratorTags.txt` | Export tag | `30` | `2398e642b04a499f...` | Plain text (`GPU Trace Data \| BASE_UNLOCKED`) |

### Spawned Process & Window Inventory (`264` Win32 poll samples + Job Object/IOCP)

- **Spawned processes**: `ngfx.exe` (×2), `ngfx-replay.exe`, `GPUTraceWatchdog.exe`, `CrashReporter.exe`, and staged target `MetallicRHITestsMaterial.exe` (all verified Medium integrity `S-1-16-8192`).
- **Nsight GUI processes (`nsightGuiProcesses`)**: `0` (`[]`).
- **Top-level windows observed**:
  - Visible Nsight windows (`nsightVisibleWindows`): `0` (`[]`).
  - Target application windows (`targetAppWindows`): `0` (`[]`, offscreen Vulkan RHI test).
  - Hidden non-GUI helper windows (`isVisible = false`): `9` (`Qt6102ThemeChangeObserverWindow`, `Qt6102ScreenChangeObserverWindow`, and `Default IME` on `ngfx.exe` and `CrashReporter.exe`).
- **Separated headless property verdict**:
  1. `noManualClick`: **`true`** (bounded CLI completed end-to-end with zero interactive input).
  2. `noNsightGuiProcess`: **`true`** (`0` GUI processes, `0` visible windows; `9` hidden Qt/IME helper windows recorded transparently).
  3. `noInteractiveDesktop`: **`false`** (executed in interactive Windows Session `1`, `WinSta0\Default`; does **not** prove Session-0 / non-interactive CI service execution).

---

## Experiment 3: Export Content Classification & Configuration-Level Gap

Every exported file was checked both against the strict native Source/IL parser ([NsightShaderCsv.py](../Tools/Perf/NsightShaderCsv.py), dialect `nsight-source-il-observed-v1`) and against generic Source/IL heuristics in [NsightHeadlessExportAudit.py](../Tools/Perf/NsightHeadlessExportAudit.py).

| Required Source/IL content property | Observed in `--auto-export` output? | Evidence |
| --- | --- | --- |
| **Shader module / entry identity** (`*.spv (<hash>)`, `OpEntryPoint`, shader module column) | **No (`false`)** | `0` of `6` exported files contain shader module or entry point identity. |
| **Source / IL lines** (`.slang`/`.hlsl`/SPIR-V/SASS numbered rows) | **No (`false`)** | `0` native Source/IL CSVs and `0` candidate shader-profiler CSVs emitted. |
| **Per-line self samples** (`Samples`, PC sample attribution) | **No (`false`)** | Only frame/range counter tables emitted; zero per-line/per-instruction PC samples. |
| **Per-line stall categories** (`Top Stall #1..#3 (Type/Samples)`) | **No (`false`)** | `GPUTRACE_REGIMES.xls` includes `44` range-level aggregate stall columns (`rangeLevelStallCountersPresent = true`), which are pass/regime hardware counters, **not** per-shader or per-line stall attribution. |
| **Shader/range selection scope** | **No (`false`)** | Scope covers whole-frame and marker/regime ranges (`D3DPERF_EVENTS.xls` / `GPUTRACE_REGIMES.xls` / `REPRO_INFO.xls`), not per-shader Source/IL selection. |

### Proof That Collection Was Not Misconfigured (`REPRO_INFO.xls`)

`BASE_UNLOCKED/REPRO_INFO.xls` from the exact same capture confirms that **every shader-profiler and symbol collection switch was active** during capture:

- `Real-Time Shader Profiler`: `Enabled`
- `Collect Shader Pipelines`: `Yes`
- `Collect External Shader Debug Info`: `Yes`
- `Trace Shader Bindings`: `Yes`
- `Recompile Cached Vulkan Shader Modules`: `Yes`
- `Warp State Sampling Interval`: `2048`
- `Metric Set`: `Top-Level Triage`, `GPU Clocks`: `Unaltered`
- Combined with `MaterialBaseline.json`: `shaderDebugMode = "capture"`, `shaderOptimization = "O1"`.

**Configuration-level gap record**: On **NVIDIA Nsight Graphics `2026.4.0.0 (build 39228586)`** with **`NsightGraphicsSDK` `0.8.0` / `0.9.2`** on **RTX 5060 (`GB206`, driver `621.01`)**, enabling `--real-time-shader-profiler` with full SPIR-V debug symbols and shader pipeline/binding collection populates the `.ngfx-gputrace` archive, but `--auto-export` exports only range/frame metrics tables (`FRAME.xls`, `GPUTRACE_FRAME.xls`, `D3DPERF_EVENTS.xls`, `GPUTRACE_REGIMES.xls`, `REPRO_INFO.xls`). No public CLI flag or SDK API exists in this version to export Source/IL CSV offline.

---

## Experiment 4 Closeout: Offline Re-Export Gate & NVIDIA Vendor Issue Checklist

Because neither `2026.4.0.0` CLI probing nor `NsightGraphicsSDK` (`0.8.0` / `0.9.2`) scanning nor the runtime `--auto-export` + `--real-time-shader-profiler` experiment revealed any offline Source/IL CSV export entry, the 3× offline re-export experiment is **not applicable on `2026.4.0.0`** and closes with the vendor checklist below.

To avoid rework when NVIDIA introduces a public CLI or SDK export entry, `NsightHeadlessExportAudit.py verify-offline-reexport` already implements and unit-tests the full 3× offline re-export gate (verifying zero Nsight GUI processes before/during/after, constant `.ngfx-gputrace` SHA-256 across 3 repeats, native `NsightSource.py` bundle import + `compare_repeats` structural identity equality, and non-zero exit code on invalid input).

### NVIDIA Vendor Verification Checklist

- **Target product**: NVIDIA Nsight Graphics (`2026.4.0.0 build 39228586`, `NsightGraphicsSDK` `0.8.0` / `0.9.2`)
- **Verified host baseline**: Windows 11 `24H2` (x64), Vulkan, NVIDIA GeForce RTX 5060 (`GB206`), driver `621.01`
- **Verified baseline capture**: `ngfx.exe --activity "GPU Trace Profiler" --auto-export --real-time-shader-profiler --architecture "Blackwell GB20x" --metric-set-name "Top-Level Triage" --set-gpu-clocks unaltered --start-with-ngfx-sdk --stop-with-ngfx-sdk` (all shader pipelines/bindings/debug-info enabled in `REPRO_INFO.xls`; emitted metrics tables only)

1. **Q1 — Standalone `.ngfx-gputrace` offline Source/IL CLI/SDK export**: Does Nsight Graphics `2026.4.0` (or a planned release) provide a supported CLI or public `NsightGraphicsSDK` API to export Source/IL per-line self samples, top stall categories, live registers, and symbol associations from an archived `.ngfx-gputrace` for a specified shader module/entry, queue, and time range without launching `ngfx-ui.exe`?
2. **Q2 — Non-interactive desktop / Session-0 execution**: If an offline export entry exists or is planned, is it supported in a non-interactive Windows desktop session (Session `0` / CI service without `WinSta0`), including avoiding Qt desktop-session dependencies?
3. **Q3 — `--auto-export` + `--real-time-shader-profiler` contract**: Is `--auto-export` intentionally scoped to `FRAME` / `GPUTRACE_FRAME` / `D3DPERF_EVENTS` / `GPUTRACE_REGIMES` / `REPRO_INFO` metrics tables, or is there a documented flag/config to emit Shader Profiler Source/IL CSV tables alongside metrics?
4. **Q4 — Integrated Graphics Capture GPU Trace export**: Will any offline Source/IL export entry also support GPU Trace Shader Profiler data captured inside integrated Graphics Capture (`.ngfx-capture`), or only standalone `.ngfx-gputrace` archives?
5. **Q5 — Versioned schema, selection provenance & error exits**: Will headless Source/IL exports provide a stable versioned CSV/JSON schema that carries explicit shader module/entry and range selection metadata and exits non-zero on missing traces or invalid selections?

**Re-open / promotion exit criterion**: Headless Source/IL export (`source_il_csv_headless_export` and `metallicctl` `perf.capabilities.source_hotspots`) may move out of `blocked` only after (a) NVIDIA ships a documented CLI/SDK entry and (b) `NsightHeadlessExportAudit.py verify-offline-reexport` passes 3/3 repeats on this host with no Nsight GUI process and verified non-zero error exit.

---

## No-UI Semantics of `Metallic(Native)?NsightSourceTests`

```powershell
ctest --test-dir E:\metallic\build-ci -R '^Metallic(Native)?NsightSourceTests$' --output-on-failure
```

Verified on `E:\metallic\build-ci` (**2/2 PASSED**, `0` skipped, zero Nsight UI involved):

| CTest target ([tests/perf/CMakeLists.txt](../tests/perf/CMakeLists.txt#L95-L100)) | Script & test count | Inputs exercised | Nsight UI / GPU required? |
| --- | --- | --- | --- |
| `MetallicNsightSourceTests` (`0.48 s`, PASS) | [TestNsightSource.py](../tests/perf/TestNsightSource.py) (`17` tests) | In-memory synthetic contract fixtures exercising [NsightSource.py](../Tools/Perf/NsightSource.py) (duplicate headers/mirrors, multiline cells, blank vs `0`, stall lower bounds, bundle SHA-256 tamper checks, `compare_repeats`). | **No** (pure Python stdlib) |
| `MetallicNativeNsightSourceTests` (`0.63 s`, PASS) | [TestNativeNsightSource.py](../tests/perf/TestNativeNsightSource.py) (`13` tests) | Checked-in historical UI-exported fixtures ([NsightSourceReal.csv](../tests/perf/fixtures/NsightSourceReal.csv) & [NsightSourceSelectedRange.csv](../tests/perf/fixtures/NsightSourceSelectedRange.csv)) + `.provenance.json` SHA-256 verification and `git checkout-index` LF preservation (`core.autocrlf=true/false`) exercising [NsightShaderCsv.py](../Tools/Perf/NsightShaderCsv.py). | **No** (pure Python stdlib + `git`) |

### What PASS and FAIL Mean in a No-UI Environment

- **What `PASS` proves**: The offline CSV parser, observed native dialect (`nsight-source-il-observed-v1`), SHA-256 bundle integrity checks, non-additive representation rules, and hotspot/source-context queries work cleanly on synthetic contracts and pinned historical UI exports without Nsight UI.
- **What `PASS` does NOT prove**: It does **not** prove Nsight Graphics is installed, GPU Trace capture works on the host, `--auto-export` emits Source/IL CSV, or headless Source/IL export is unblocked.
- **What `FAIL` means**: Either (a) a regression in `Tools/Perf/NsightSource.py` / `Tools/Perf/NsightShaderCsv.py` or Python runtime, or (b) working-tree byte corruption of the pinned `-text` CSV fixtures (for example, pre-`.gitattributes` CRLF conversion causing a mismatch against `fixture_sha256` in `.provenance.json`).
