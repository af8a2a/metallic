# First-frame graphics PSO evidence

This report compares the native graphics pipeline calls made by two editor smoke runs. It does not change warmup behavior or establish complete graphics recipe coverage ([issue 65](https://github.com/af8a2a/metallic/issues/65)).

Run from the repository root in PowerShell 7. Use the same newly built editor, sample, display profile, and equivalent starting caches for both runs. For cold-cache evidence, isolate the cache state per run; a sequential run that inherits the first run's cache is not a cold A/B. Disable custom smoke modes that bypass the ordinary frame loop. `hdr-calibration` is a small presentation smoke; use a representative scene to measure its graphics paths.

```powershell
$env:METALLIC_SMOKE_TEST_SAMPLE = 'hdr-calibration'
$env:METALLIC_SMOKE_TEST_FRAMES = '1'
$env:METALLIC_OUTPUT_PROFILE = 'SDR_sRGB'
& .\build-dev\Source\Metallic.exe --full-shader-warmup --smoke-test *> full-warmup.log
if ($LASTEXITCODE -ne 0) { throw 'Full warmup smoke failed' }
& .\build-dev\Source\Metallic.exe --skip-shader-warmup --smoke-test *> skip-warmup.log
if ($LASTEXITCODE -ne 0) { throw 'Skip warmup smoke failed' }
python -B .\Tools\Perf\ReportFirstFrameGraphicsPSO.py --full-log full-warmup.log --skip-log skip-warmup.log
```

Supply complete, unfiltered info-level logs from one process per file. Keep logs out of source control. The report splits initialization (`startup`) from the frame sequence up to the **first successful main-window present** (`firstFrame`). Attempts before that present still count. With no successful present, missing mode or frame markers, or unmatched graphics call records, the report fails rather than reporting zero. It checks that both logs name the same startup workload; it cannot verify that the binary, environment or caches match.

`graphics` counts the renderer's Vulkan calls, `external-graphics` includes the editor's custom display pipelines, and `imgui-backend` counts the bundled backend's direct calls. A driver cache hit still counts. Requested batch size and non-success results are reported separately, and `reportedNativeCacheHits` only counts affirmative feedback, not unknown feedback. Repeated PSO calls count individually; the identifiable first-frame requests include their PSO hash and logged shader/entry, not a complete recipe. The bundled backend's pipeline identities are not available from its dispatch. `graphicsStagesSkipped` is the warmup shader-request count when logged, not a PSO count. Shader objects, compute and ray-tracing calls are outside this report.
