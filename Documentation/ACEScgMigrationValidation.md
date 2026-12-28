# ACEScg validation notes

## HDR output

**2026-12-16 — Windows main-window presentation passed; physical calibration not measured.** This run covers display negotiation and presentation of the built-in `hdr-calibration` pattern. The pattern supplies display-referred values directly, so the run does not validate a scene's ACEScg conversion, exposure or grading. See [Display output](DisplayOutput.md) for the profiles and [meter procedure](DisplayOutput.md#record-physical-luminance).

### Environment and results

- Windows x64, GeForce RTX 5070 Ti, driver 621.01. The window reported `windowHDR=true` throughout.
- Prebuilt Debug `Metallic.exe` from the [editor verification checkout](https://github.com/af8a2a/metallic/tree/2865baafe071acc4624322e6f4d12825bc39f9a8), SHA-256 `8ad3ef82e4f513561420abb4d10934545cb9c8b96fbb680af1a65fceae37e9b8`. The launch directory was the `f9381790` checkout, not a new build of that revision. The calibration graph, display-output shader and FinalBlit shader match between the two revisions.
- Configured paper white **203 nits**, mastering peak **1000 nits**. System SDR white **240 nits**, estimated peak **1160 nits**. The latter two values are from the [original SDL window property conversion](https://github.com/af8a2a/metallic/blob/2865baafe071acc4624322e6f4d12825bc39f9a8/Source/Runtime/Render/Core/DisplayOutput.h#L52), not an instrument.

| Separate launch: requested → active | `vkFormat` | `vkColorSpace` | Successful presents |
| --- | ---: | ---: | ---: |
| `SDR_sRGB` → `SDR_sRGB` | 50 | 0 | 4/4 |
| `HDR_scRGB` → `HDR_scRGB` | 97 | 1000104002 | 4/4 |
| `HDR10_PQ` → `HDR10_PQ` | 64 | 1000104008 | 4/4 |

A fourth process started with SDR requested. The [smoke loop](../Source/Editor/EditorApplication.cpp#L646) switched **before** the first rendered frame, then every four frames: scRGB → HDR10/PQ → SDR → scRGB. Each group had four successful presents with the same format and color-space pair as above. Initialization alone was not counted. All four processes exited zero, with no SDR fallback on an HDR request.

In all three 2400 × 1350 PPM captures, the four upper neutral patch centers read **168, 255, 255, 255** in each RGB channel. This matches the **SDR preview** for 203-nit paper white. [The capture path](../Source/Editor/EditorResourceInspectorSmoke.cpp#L234) converts FP16 to SDR and clips it; in PQ mode it reads the composition before PQ encoding. Equal preview bytes do not show that the panel clipped the highlights or that the HDR signals matched. The [GPU patch test](../tests/rhi/DisplayOutputTests.cpp#L341) checked linear values separately in the [patched run](#gpu-signal-checks).

### Reproduction

Run from the workspace root in a fresh PowerShell session with Windows HDR on. Point `$editor` at a compatible configured editor binary. Use a new output directory; do not set other smoke options. The cache settings below isolate these launches from existing shader caches.

```powershell
$editor = (Resolve-Path .\build\Source\Metallic.exe).Path
$out = (New-Item -ItemType Directory -Path (Join-Path '.tmp' ([guid]::NewGuid().ToString())) -Force).FullName
Get-FileHash $editor -Algorithm SHA256
$env:METALLIC_PSO_CACHE_DIRECTORY = "$out/pso"
$env:METALLIC_SLANG_CACHE_DIRECTORY = "$out/slang"
$env:METALLIC_VK_NATIVE_BINARY_CACHE_DIR = "$out/native"
$env:METALLIC_SMOKE_TEST_SAMPLE = 'hdr-calibration'
$env:METALLIC_SMOKE_TEST_FRAMES = '4'
Remove-Item Env:METALLIC_SMOKE_TEST_OUTPUT_PROFILES -ErrorAction SilentlyContinue
foreach ($profile in 'SDR_sRGB', 'HDR_scRGB', 'HDR10_PQ') {
    $env:METALLIC_OUTPUT_PROFILE = $profile
    $env:METALLIC_SMOKE_TEST_CAPTURE = "$out/$profile.ppm"
    & $editor --smoke-test --skip-shader-warmup *> "$out/$profile.log"
    if ($LASTEXITCODE -ne 0) { throw "Smoke failed: $profile" }
}
Remove-Item Env:METALLIC_SMOKE_TEST_CAPTURE
$env:METALLIC_OUTPUT_PROFILE = 'SDR_sRGB'
$env:METALLIC_SMOKE_TEST_OUTPUT_PROFILES = '1'
$env:METALLIC_SMOKE_TEST_FRAMES = '16'
& $editor --smoke-test --skip-shader-warmup *> "$out/cycle.log"
if ($LASTEXITCODE -ne 0) { throw 'Profile switch smoke failed' }
Select-String -Path "$out/*.log" -Pattern '\[DisplayOutput\]|\[Smoke\] Presented editor frame'
```

For each present, check the most recent `[DisplayOutput]` entry against the requested sequence and the [supported pairs](DisplayOutput.md). SDR can negotiate another supported 8-bit pair. A successful process exit alone does not exclude fallback. Keep the generated files outside source control.

### Moving the main window between two HDR displays

**2026-12-16 — the original editor kept the first monitor’s readings; the patched editor refreshed both values on each move.** Both displays had Windows HDR enabled. An independent DisplayConfig query on the active paths provided the reference SDR white (`80 × SDRWhiteLevel / 1000`). The editor columns show system SDR white / reported peak in nits, not measurements of either panel.

| Main window location | Native desktop size | Windows SDR white | Original editor | Patched editor |
| --- | --- | ---: | ---: | ---: |
| P275MV PLUS (start) | 3840 × 2160 | 240 | 240 / 1160 | 240 / 1160 |
| H27T22S | 2560 × 1440 | 384 | 240 / 1160 | 384 / 380 |
| P275MV PLUS (return) | 3840 × 2160 | 240 | 240 / 1160 | 240 / 1160 |

To reproduce, use the separate-launch recipe above with 192 iterations per profile and no cycling. Move the same main window fully onto the second display after observing 24 presents, then back after 96, without explicitly resizing. Check the window rectangle in native desktop coordinates, the new `[DisplayOutput]` record after each move, and subsequent presents.

The patched Debug editor (SHA-256 `020c9053201630ac13a4d4aefe3d746cd4d7cb06af6e00be7284d77e0f0b57e2`) and focused tests used the changed sources with the existing `2865baaf` MSVC build recipes and libraries in isolation. This was not a full build of the current branch. Both original and patched runs presented 192/192 frames per profile. All **576 patched presents** retained the requested Vulkan pairs, `windowHDR=true` and manual targets of 203/1000 nits. The [Windows query](../Source/Editor/WindowsDisplayLuminance.cpp) reads DXGI peak independently of white. On H27T22S, the reported 380-nit peak is below the 384-nit system white. Following that white should warn and prevent adopting 380 as the mastering target, not disable HDR.

A separate **pre-fix** scRGB control explicitly resized the editor after 65 and 140 presents. It still logged 240 on the secondary display and **failed** the present-count check (190 successful presents from 192 submissions, exit zero). This control was not repeated with the patch and is excluded from the no-resize totals.

### GPU signal checks

All six [luminance CPU tests](../tests/rhi/DisplayLuminanceTests.cpp) passed, including the 384/380 case. Three Vulkan tests ran with validation enabled and passed without skips:

- `hdr_surface_format_negotiation` checked profile selection.
- `hdr_display_output_pixels` read back the FinalBlit calibration pattern. The expected linear scRGB values at 80, 203, 400 and 1000 nits are **1, 2.5375, 5 and 12.5**.
- [`hdr_editor_imgui_composite`](../tests/rhi/EditorDisplayTests.cpp#L149) used four equivalent neutral inputs, checked the FP16 composition (absolute error below 0.015), then compared packed HDR10 RGB against a CPU BT.2020/ST 2084 reference (at most one 10-bit code per channel). These are separate GPU checks, not readings from the SDR screenshots.

These runs did not verify panel luminance, metadata reception by the display, HDR-to-SDR monitor transitions, toggling Windows HDR, or detached-window output. The [archived migration report](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/ACEScgMigrationValidation.md) and [earlier Windows smoke](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/DisplayOutput.md) describe separate runs.
