# Nsight Capture Runtime Integrity on Windows

Windows creates a new process at the lower of the launching user's token
integrity level and the target executable file's mandatory integrity label. A
Low-integrity target (`S-1-16-4096`, `RID 4096`) cannot write Medium-integrity
(`S-1-16-8192`, `RID 8192`) report or cache objects even when the user account
has discretionary `Modify` permissions. See
[Microsoft Mandatory Integrity Control](https://learn.microsoft.com/en-us/windows/win32/secauthz/mandatory-integrity-control).

## Failure Mode (Child vs. Launcher Integrity)

When a build output directory or executable inherits a
`Low Mandatory Level:(NW)` label:

1. The shell, Python driver, and `ngfx.exe` host run at **Medium** (or High),
   while the **actual child process launched by Nsight** (`MetallicRHITests*.exe`
   or `Metallic.exe`) starts at **Low**.
2. The Low child fails both:
   - RHI HTML report creation (`<output-dir>/reports/<timestamp>/report.html`,
     logging `HTML report failed`), and
   - `StreamerSubsystem` scene-streaming source-identity writes to
     `PROJECT_SOURCE_DIR/.cache/scene-streams/*.source`
     (`Cannot write scene streaming source identity`).
3. Because `.cache/scene-streams` is anchored to `PROJECT_SOURCE_DIR`, changing
   the working directory or `TEMP` does **not** bypass this failure.
4. Do **not** misdiagnose this as a scene compilation or renderer bug:
   - In Present-based captures (`Metallic.exe`), the failed streaming cache
     write aborts scene compilation and causes Nsight to export a **UI-only**
     capture whose filename and exit code look superficially normal.
   - Checking `icacls` only on the shell or `ngfx.exe` misses the defect.
   - Running a Python write probe misses the defect because `python.exe` does
     not carry the Low label.
   - A native zero-test GTest invocation (`--gtest_filter=__MetallicIntegrityProbeNoMatch__`)
     reproduces the HTML report write failure immediately without running GPU cases.

## Repository Enforcement & Byte-Copy Staging

Metallic enforces fail-closed integrity checks at both the capture-driver
boundary and the in-process Nsight SDK boundary:

1. **Pre-capture & live child-process guard (`Tools/Perf/NsightCaptureStaging.py`)**:
   - Inspects host `TokenIntegrityLevel` (`GetTokenInformation`) and target
     file mandatory labels (`GetNamedSecurityInfoW` with
     `LABEL_SECURITY_INFORMATION`).
   - Launches `ngfx.exe` inside a Win32 Job Object associated with an I/O
     Completion Port (`JOB_OBJECT_MSG_NEW_PROCESS` + `JobObjectBasicProcessIdList`)
     and queries the **actual Nsight-launched child process's**
     `TokenIntegrityLevel`.
   - If the target child process runs below `SECURITY_MANDATORY_MEDIUM_RID`
     (`8192`), the tool immediately terminates the Job Object, deletes any
     partial `.ngfx-capture` / `.ngfx-gputrace` artifacts from the aborted run,
     writes a failed `CaptureManifest.json`, and exits with code `2`.
   - If the target child process token cannot be directly observed, the tool
     fails explicitly rather than assuming Medium integrity.
2. **In-process C++ guard (`Source/Runtime/Render/Profiling/NsightGraphicsCapture.cpp`)**:
   - `beginExternalNsightGpuTrace` and
     `NsightGraphicsCapture::initializeBeforeGraphics` check
     `GetTokenInformation(GetCurrentProcessToken(), TokenIntegrityLevel, ...)`
     and fail with an explicit error if the process is below Medium integrity.
3. **Pure byte-copy staging + SHA-256 manifest**:
   - Copies the exact bytes of the target `.exe`, all sibling `*.dll` files,
     and required helper executables (such as `MetallicNsightReplay.exe` beside
     `Metallic.exe`) into a **fresh directory created in a Medium (or higher)
     execution context**, without copying NTFS security descriptors.
   - Independently re-hashes every staged binary from disk, confirms exact
     SHA-256 parity with the current build before and after capture, and checks
     that neither the staging directory nor any staged file inherited a Low
     mandatory label.
   - Writes `CaptureManifest.json` (`protocol: metallic-nsight-capture-integrity-v1`)
     recording source/staged file SHA-256s and labels, host and observed child
     `TokenIntegrityLevel`s, Nsight Graphics CLI/replayer versions, NVIDIA GPU
     driver version, capture/trace/HTML-report/`.cache/scene-streams` artifact
     proofs, non-UI-only workload checks, and `ngfx-replay` verification.

## Diagnosis & Recovery Steps

Keep all staged runtimes, manifests, and captures outside Git (e.g. under a
temporary directory such as `%TEMP%\metallic-nsight-capture`).

### 1. Diagnose a suspect build executable

Check the executable's NTFS mandatory label and probe the actual child process
without modifying build permissions:

```powershell
icacls E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe

E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\NsightCaptureStaging.py probe `
  --exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe `
  --output-dir "$env:TEMP\nsight-probe-check" `
  --native-html-report-probe
```

- If the target child runs at Low integrity (`S-1-16-4096`), `probe` exits with
  code `2` (`ERROR [LowIntegrity]`) and leaves no deceptive trace.
- Never broaden repository or build ACLs to work around the issue; keep the
  original build output unchanged and use byte-copy staging below.

### 2. Stage a verified Medium runtime

```powershell
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\NsightCaptureStaging.py stage `
  --exe E:\metallic\build-ci\Source\Metallic.exe `
  --stage-dir "$env:TEMP\nsight-staged-editor" `
  --manifest "$env:TEMP\nsight-staged-editor-manifest.json"
```

Re-stage or re-verify hashes against the current build before every subsequent
capture; stale staged binaries are rejected by `verify_staged_runtime_against_source`.

### 3. Run a Medium capture, write HTML report + `.cache/scene-streams`, and replay

Graphics Capture (`Metallic.exe` rendering `virtual-shadow-map-sponza` via
`METALLIC_SMOKE_TEST_SAMPLE`, which writes
`PROJECT_SOURCE_DIR/.cache/scene-streams/*.source` and a non-UI-only rendered
frame, paired with the direct native Medium RHI HTML-report probe, followed by
`ngfx-replay --present-hidden --loop-count 3`):

Note: Nsight Graphics `ngfx.exe --activity "Graphics Capture"` saves captures to
`Documents\NVIDIA Nsight Graphics\GraphicsCaptures\*.ngfx-capture` even when
`--output-dir` is passed. `NsightCaptureStaging.py` parses `Capture saved to:`
from `ngfx.exe` output, relocates the `.ngfx-capture` file into
`<output-dir>\capture\` with SHA-256 verification, and cleans up any partial
artifact there on Low-integrity abort.

```powershell
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\NsightCaptureStaging.py capture `
  --exe E:\metallic\build-ci\Source\Metallic.exe `
  --output-dir "$env:TEMP\nsight-vsm-sponza-capture" `
  --activity "Graphics Capture" `
  --workload-profile editor-smoke `
  --target-args "--smoke-test --skip-shader-warmup" `
  --env METALLIC_SMOKE_TEST_HIDDEN=1 `
  --env METALLIC_SMOKE_TEST_SAMPLE=virtual-shadow-map-sponza `
  --env METALLIC_SMOKE_TEST_FRAMES=120 `
  --frame-index 30 `
  --frame-count 1 `
  --require-scene-stream-write `
  --html-report-probe-exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe `
  --verify-replay `
  --replay-loop-count 3
```

To run replay independently from an existing `CaptureManifest.json`:

```powershell
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\NsightCaptureStaging.py replay `
  --manifest "$env:TEMP\nsight-vsm-sponza-capture\CaptureManifest.json" `
  --loop-count 3
```

To run a staged Medium GPU Trace Profiler capture on an RHI VSM acceptance case
(writing `reports/*/report.html`, `VirtualShadowMapAcceptance.json`,
`.cache/scene-streams/*.source`, and `.ngfx-gputrace` from one process):

```powershell
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\NsightCaptureStaging.py capture `
  --exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe `
  --output-dir "$env:TEMP\nsight-vsm-gputrace" `
  --activity "GPU Trace Profiler" `
  --workload-profile rhi-vsm-acceptance `
  --rhi-output-dir "$env:TEMP\nsight-vsm-gputrace\rhi-output" `
  --target-args "--filter virtual_shadow_map_acceptance --rhi-bindless --rhi-no-validation --output-dir $env:TEMP\nsight-vsm-gputrace\rhi-output" `
  --env "METALLIC_VSM_ACCEPTANCE_CASES=<path-to-diagnostic-nsight-cases.json>" `
  --start-with-ngfx-sdk `
  --stop-with-ngfx-sdk `
  --architecture "Blackwell GB20x" `
  --metric-set-name "Top-Level Triage" `
  --set-gpu-clocks unaltered `
  --trace-timeout 120 `
  --require-html-report
```

### 4. Offline manifest verification & unit tests

```powershell
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\NsightCaptureStaging.py verify `
  --manifest "$env:TEMP\nsight-vsm-sponza-capture\CaptureManifest.json" `
  --require-replay `
  --require-html-report `
  --require-scene-stream-write

E:\metallic\.venv\Scripts\python.exe -B -m unittest tests\perf\TestNsightCaptureStaging.py -v
```
