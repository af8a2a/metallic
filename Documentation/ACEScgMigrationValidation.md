# ACEScg validation notes

## HDR output

**2026-12-16 — Windows main-window presentation passed; physical calibration not measured.** This run covers display negotiation and presentation of the built-in `hdr-calibration` pattern. The pattern supplies display-referred values directly, so the run does not validate a scene's ACEScg conversion, exposure or grading. See [Display output](DisplayOutput.md) for the profiles and [meter procedure](DisplayOutput.md#record-physical-luminance).

### Environment and results

- Windows x64, GeForce RTX 5070 Ti, driver 621.01. The window reported `windowHDR=true` throughout.
- Prebuilt Debug `Metallic.exe` from the [editor verification checkout](https://github.com/af8a2a/metallic/tree/2865baafe071acc4624322e6f4d12825bc39f9a8), SHA-256 `8ad3ef82e4f513561420abb4d10934545cb9c8b96fbb680af1a65fceae37e9b8`. The launch directory was the `f9381790` checkout, not a new build of that revision. The calibration graph, display-output shader and FinalBlit shader match between the two revisions.
- Configured paper white **203 nits**, mastering peak **1000 nits**. System SDR white **240 nits**, estimated peak **1160 nits**. The latter two values are from the [window property conversion](../Source/Runtime/Render/Core/DisplayOutput.h#L52), not an instrument.

| Separate launch: requested → active | `vkFormat` | `vkColorSpace` | Successful presents |
| --- | ---: | ---: | ---: |
| `SDR_sRGB` → `SDR_sRGB` | 50 | 0 | 4/4 |
| `HDR_scRGB` → `HDR_scRGB` | 97 | 1000104002 | 4/4 |
| `HDR10_PQ` → `HDR10_PQ` | 64 | 1000104008 | 4/4 |

A fourth process started with SDR requested. The [smoke loop](../Source/Editor/EditorApplication.cpp#L902) switched **before** the first rendered frame, then every four frames: scRGB → HDR10/PQ → SDR → scRGB. Each group had four successful presents with the same format and color-space pair as above. Initialization alone was not counted. All four processes exited zero, with no SDR fallback on an HDR request.

In all three 2400 × 1350 PPM captures, the four upper neutral patch centers read **168, 255, 255, 255** in each RGB channel. This matches the **SDR preview** for 203-nit paper white. [The capture path](../Source/Editor/EditorResourceInspectorSmoke.cpp#L234) converts FP16 to SDR and clips it; in PQ mode it reads the composition before PQ encoding. Equal preview bytes do not show that the panel clipped the highlights or that the HDR signals matched. The [GPU patch test](../tests/rhi/DisplayOutputTests.cpp#L341) checks linear values separately and was not run here.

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

This run did not verify panel luminance, metadata reception by the display, switching physical monitors, toggling Windows HDR, or detached-window output. The [archived migration report](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/ACEScgMigrationValidation.md) and [earlier Windows smoke](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/DisplayOutput.md) describe separate runs.
