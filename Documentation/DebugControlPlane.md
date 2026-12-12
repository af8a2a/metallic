# Debug control plane

Start the editor with `--debug-control` and select the target PID. On Windows, the CLI connects to the process over a named pipe. Use `--session` with the session from `hello` when issuing a sequence of requests. The debug server is opt-in.

```powershell
$ctl = 'build/Source/metallicctl.exe'
$hello = & $ctl --pid $EnginePid --json hello | ConvertFrom-Json -AsHashtable
$target = @('--pid', "$EnginePid", '--session', $hello.result.session, '--json')
$graph = (& $ctl @target rg graph | ConvertFrom-Json -AsHashtable).result
$graph.passes | Select-Object name, active, checkpoints, checkpointAvailability
$graph.passes | Where-Object name -CEQ 'FinalBlit' | ForEach-Object { $_.checkpointResources }
```

[Checkpoint discovery](DebugCheckpointDiscovery.md) describes how to read declarations before execution, select resources from completed work and distinguish an unsupported operation from a conditional boundary.

## Publishers

Use a node's graph name as `--pass`. In this table `P` means that name. Resource IDs are case-sensitive. A graph may contain several instances of the same pass type.

| Publisher | Checkpoint | Resource contract |
| --- | --- | --- |
| Render graph executor | `AfterPass` | Successful passes publish graph bindings as `P.field` with their current states. The executor adds this boundary if the pass has not published it. Explicit lists can override the default declaration. |
| `SceneMaterialVisualizationPass` | `MaterialVisualization` | `P.color` after material visualization writes its RGBA8 output |
| `ScenePathTracePass`, `SceneRealtimeLightingPass`, `VisibilityBufferDeferredPass` | `PathTraceOutput`, `RealtimeLighting`, `DeferredLighting` respectively | `P.color` after successful shading. Use the reported layout for the selected output mode. |
| `AutoExposurePass`, `ColorGradingLUTPass`, `FinalBlitPass` | `PostprocessParameters` | `P.color`, `P.lut`, `P.color` respectively after the dispatch. The LUT is a 64³ RGBA16F texture. Set `slice` and `sliceCount` in the capture spec. Full snapshots also include the parameter values. |
| `VirtualShadowMapPass` | `VirtualShadowMapPages` | Shader-read `atlas` (D32 depth, f32 elements), `pageTable` and `projections` (u32 words). Use `P.statistics` at `AfterPass` for the published counters. |
| `VirtualShadowMapLightsPass` | `AfterPass` | Graph bindings and conditional private diagnostic resources. The first visit supplies the capture. |
| `RayTracedShadowPass` and legacy alias `ScreenSpaceShadowPass` | `ShadowRayCapture` | Only with `diagnosticCaptureRays`. `shadowRays` contains one 80-byte record per pixel in General state. `shadowParameters` is shader-readable storage for probes, without transfer-source usage. |
| `VisibilityBufferPass` | `AfterEarlyCull`, `AfterLateCull`, `AfterPass` | Produced `gpuScene.P.*` and `streaming.P.*` views. The compiled list also covers traversal, stream updates, demand, frontier, prefetch and per-phase classification, bins, raster and resolve. `StreamEarlyWorkload` and `StreamLateWorkload` need prebinning and workload diagnostics. `BeforeStreamEarlySoftware` and `BeforeStreamLateSoftware` carry dispatch metadata only. |
| `GPUDrivenStreamAssetPass` | `AfterTraversal`, `AfterEarlyCull`, `AfterLateCull`, `AfterPass` | Streaming and GPUScene views. RTAS visualization declares traversal and `AfterPass` only. |
| `GlobalDistanceFieldPass`, `MeshDistanceFieldDebugPass` | `GlobalDistanceField`, `MeshDistanceField` respectively | Field metadata and, for mesh fields, shader-read `atlas` |
| Registered subsystem views | `AfterGraph` | `subsystem.ID.*` bindings published by the owner |

Output checkpoints use the graph's actual state after a successful write. Copies run outside dynamic rendering and restore the same state. A pass may skip work, and an inactive output may be uninitialized. A storage buffer can support a GPU probe without transfer usage. Textures can be copied on a suitable queue and cannot serve as buffer probes.

## Capture and check

For the example node names below, confirm the bindings on the target graph first.

```powershell
& $ctl @target inspect texture FinalBlit.color --pass FinalBlit --checkpoint PostprocessParameters --roi '0,0,8,8' --wait
& $ctl @target inspect buffer pageTable --pass Shadows --checkpoint VirtualShadowMapPages --count 16 --wait
& $ctl @target capture batch --spec Documentation/DebugCapture.example.json --wait
& $ctl @target probe --spec Documentation/DebugProbe.example.json --wait
& $ctl @target capture export $job --out $newDirectory
& $ctl --capture $newDirectory --json stats
```

Use a single `batches` array to place related requests in one execution. Each job keeps its own evidence stamp and immutable bytes. `--wait` polls until the job completes. A completed job may be exported to a new directory. Offline `eval` reads the manifest and binary artifacts without the engine. See also [performance capabilities](PerfCapabilities.md).

## Repeat the end-to-end test

The streaming test fixture runs without opening an editor. The optional IPC step is enabled only for this invocation and exits when it sees the completion file or reaches its 90-second deadline. Use a fresh run directory and substitute your configured build for `build`. From a PowerShell session at the repository root, run

```powershell
$build = 'build'
$ctl = Join-Path $build 'Source/metallicctl.exe'
$run = Join-Path $PWD ".tmp/debug-$([guid]::NewGuid())"
$null = New-Item -ItemType Directory -Path $run
$previous = $env:METALLIC_TEST_DEBUG_CONTROL_E2E
$env:METALLIC_TEST_DEBUG_CONTROL_E2E = '1'
try {
    $fixture = Start-Process -FilePath (Join-Path $build 'tests/MetallicRHITests.exe') -PassThru -WindowStyle Hidden -ArgumentList @(
        '--rhi-bindless', '--rhi-validation', '--gtest_filter=*DebugControl*stream*shadow*checkpoints*',
        '--output-dir', ('"' + $run + '"'))
} finally { $env:METALLIC_TEST_DEBUG_CONTROL_E2E = $previous }
try {
    $deadline = [DateTime]::UtcNow.AddMinutes(3)
    do {
        if ($fixture.HasExited -or [DateTime]::UtcNow -ge $deadline) { throw 'Fixture unavailable' }
        Start-Sleep -Milliseconds 200
        $null = & $ctl --pid $fixture.Id --timeout-ms 1500 --json hello 2>$null
    } while ($LASTEXITCODE -ne 0)
    & ./tests/debug/DebugControlE2E.ps1 -EnginePid $fixture.Id -CaptureDirectory "$run/capture" -CtlPath $ctl
    & ./tests/debug/DebugProbeE2E.ps1 -EnginePid $fixture.Id -CaptureDirectory "$run/probe" -CtlPath $ctl
} finally {
    if (!$fixture.HasExited) { New-Item -ItemType File -Path "$run/DebugControl.finished" }
    $fixture.WaitForExit()
}
if ($fixture.ExitCode) { throw 'RHI fixture failed' }
```

The scripts accept an existing compatible engine PID as well. They require a streaming node named `GPUDriven`. The capture test also expects `FinalBlit` with a readable color output. Neither script changes the scene or shuts down the target.
