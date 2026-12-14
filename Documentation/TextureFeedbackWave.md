# Texture feedback wave aggregation

## Status and default value

- **Decision (Issue #29)**: **Not adopted for production.**
- **`ScenePathTracePass.textureFeedbackWave`**: **Default `false`, diagnostic-only.**
- **`ScenePathTracePass.diagnosticTextureFeedbackWaveHistogram`**: **Default `false`, diagnostic-only** (requires `textureFeedbackWave = true`, `VK_KHR_shader_maximal_reconvergence`, and `computeSubgroupBallotArithmetic`).

Production compute path tracing (OpenPBR, standard, guide variants, ray pipelines, deferred, realtime, and split-primary paths) retains per-lane atomics (`InterlockedMin` / `InterlockedAdd`) in `Shaders/Modules/StreamTextureSampling.slang`. Enabling `textureFeedbackWave` logs a compile-time diagnostic notice in `ScenePathTracePass::compile`.

## Mechanism and scope

When explicitly enabled for diagnostics on an unsplit compute path tracer with `VK_KHR_shader_maximal_reconvergence` and compute subgroup ballot/arithmetic support, `PathTraceShaderPolicy` pairs `METALLIC_TEXTURE_FEEDBACK_WAVE=1` with the `spvMaximalReconvergenceKHR` capability and `[MaximallyReconverges]` compute entry attribute. Both enter shader cache identity, and `NativeShaderWarmup` checks `OpExecutionMode MaximallyReconvergesKHR` (`6023`) before pipeline creation on another device.

Inside `recordTextureDemand` (`Shaders/Modules/StreamTextureSampling.slang`), participating lanes iterate over distinct texture keys via `WaveActiveMin` / `WaveActiveSum` so one elected lane (`WaveIsFirstLane()`) issues one `InterlockedMin` and one `InterlockedAdd` per texture key. When `METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM=1` is also enabled, `ScenePathTraceResources` allocates an extra `132`-word diagnostic tail (`kTextureFeedbackWaveHistogramWords = 4 + 2 * 64`) at the end of `demandHits` recording:
- `wave_calls`, `lane_calls`, `wave_iterations`, `subgroup_size`
- 64 buckets for distinct texture keys per wave (`1..64+`)
- 64 buckets for active lanes per wave (`1..64+`)

Importantly, production demand collection is already subsampled to 1-in-8 launch tiles in `withTextureFeedbackSampling` (`Shaders/Modules/ScenePathTypes.slang:80-85`).

## Focused validation (AC1 & AC2)

Verified on **NVIDIA GeForce RTX 5060** (driver `621.01`, Vulkan SDK/VVL `1.4.363.0`, `RelWithDebInfo`, 2026-12-14):

```powershell
.\build-ci\tests\MetallicVulkanDeviceFeaturesTests.exe --gtest_filter=DeviceFeatures.MaximalReconvergenceIsOptionalAndRequiresExtensionAndFeature
.\build-ci\tests\MetallicShaderRequestsTests.exe --gtest_filter=ShaderRequests.*
.\build-ci\tests\MetallicRHITestsMaterial.exe --rhi-bindless --rhi-bindless-mode=mapped --rhi-validation --gtest_filter=RHIRendering.texture_feedback_wave:RHIRendering.texture_feedback_wave_histogram
.\build-ci\tests\MetallicRHITestsMaterial.exe --rhi-bindless --rhi-bindless-mode=native --rhi-validation --gtest_filter=RHIRendering.texture_feedback_wave:RHIRendering.texture_feedback_wave_histogram
```

| Test | Mode | Result | Notes |
| --- | --- | --- | --- |
| `DeviceFeatures.MaximalReconvergenceIsOptionalAndRequiresExtensionAndFeature` | CPU | PASS | Confirms optional extension/feature gating |
| `RHIRendering.texture_feedback_wave` | `mapped` & `native` (`--rhi-validation`) | PASS (0 VUIDs) | Exact word-for-word oracle match across all 9 key/activity patterns |
| `RHIRendering.texture_feedback_wave_histogram` | `mapped` & `native` (`--rhi-validation`) | PASS (0 VUIDs) | Verifies exact `wave_calls`, `lane_calls`, `wave_iterations`, and key/lane histogram buckets |

## Production evaluation (RTX 5060, 2026-12-14)

Measured with `Tools/Perf/MeasureTextureFeedbackWave.py` (`15` serialized processes: `2` validation-on correctness runs, `1` untimed wave-histogram diagnostic run, and `3` validation-off ABBA rounds = `12` timed processes):

```powershell
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\MeasureTextureFeedbackWave.py run `
  --executable .\build-ci\tests\MetallicRHITestsMaterial.exe `
  --output-dir <output-dir> --rounds 3 --width 512 --warmup-frames 16 --timing-frames 32
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\MeasureTextureFeedbackWave.py verify `
  --summary <output-dir>\Summary.json
```

Workload setup: `512x512`, `56` frames (`16` warmup + `32` timed + `8` temporal capture frames), `256x256` KTX2 textures with active streaming feedback (`streamingEnabled = true`, `63` feedback frames, identical `feedbackTotalHits` across arms), `acescg`, Slang `O1`, `METALLIC_VK_COMPUTE_BACKEND=pipeline`, isolated PSO-cache and pipeline-recipe directories per process.

### Correctness and SPIR-V identity

Both validation-on runs (`correctness-wave-off`, `correctness-wave-on`) exited with `0` VUIDs, exact byte-for-byte parity across all `16` readback artifacts (`48,234,496` bytes per case: final HDR, `8` temporal frames, and `7` denoiser guides), and distinct target SPIR-V with `OpExecutionMode MaximallyReconvergesKHR` (`6023`) emitted only when `textureFeedbackWave = true`:

| Case | `wave-off` SPIR-V bytes / SHA-256 prefix | `wave-on` SPIR-V bytes / SHA-256 prefix | `MaximallyReconvergesKHR` (`off` / `on`) | `feedbackTotalHits` | Readback parity (`16` files / `48,234,496` B) |
| --- | --- | --- | --- | --- | --- |
| `CoherentOpaque-KTX2` | `704,936` / `edd65a5d36e3dc40` | `720,456` / `2f50041303746cc3` | `false` / `true` | `37,112,040` | Byte-identical (`0` mismatches) |
| `ABeautifulGame-KTX2` | `1,138,060` / `60d6c42beba347d9` | `1,178,972` / `1d92cadbbba54066` | `false` / `true` | `7,017,587` | Byte-identical (`0` mismatches) |
| `Sponza-KTX2` | `1,249,592` / `4799b87bbc030663` | `1,303,752` / `9e62cd4157ae89ce` | `false` / `true` | `41,302,283` | Byte-identical (`0` mismatches) |
| `Diverse32-KTX2` | `704,936` / `edd65a5d36e3dc40` | `720,456` / `2f50041303746cc3` | `false` / `true` | `35,805,300` | Byte-identical (`0` mismatches) |
| `Sky-Control` | `704,936` / `edd65a5d36e3dc40` | `720,456` / `2f50041303746cc3` | `false` / `true` | `0` | Byte-identical (`0` mismatches) |

### Per-wave texture key cardinality and applicability domain (AC4)

Captured on `diagnostic-wave-histogram` (`63` frames, subgroup size `32`; `lane_calls == feedback_total_hits` verified exact on all `5` cases):

| Case | `wave_calls` | `lane_calls` | `wave_iters` | Atomic reduction | Mean `K` | Mean active lanes | `p50` / `p90` / `p95` / `p99` / `max K` | `K==1` | `K<=2` | `K<=4` | `K>=8` | `K>=16` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `CoherentOpaque-KTX2` | `2,311,743` | `37,112,040` | `3,215,562` | `11.54x` | `1.39` | `16.05` | `1 / 2 / 2 / 2 / 2` | `60.9%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` |
| `ABeautifulGame-KTX2` | `476,237` | `7,017,587` | `861,716` | `8.14x` | `1.81` | `14.74` | `1 / 4 / 4 / 5 / 10` | `56.4%` | `77.0%` | `96.7%` | `0.01%` | `0.0%` |
| `Sponza-KTX2` | `1,883,007` | `41,302,283` | `8,389,307` | `4.92x` | `4.46` | `21.93` | `2 / 10 / 11 / 12 / 19` | `37.2%` | `51.3%` | `59.2%` | `29.7%` | `0.01%` |
| `Diverse32-KTX2` | `1,919,688` | `35,805,300` | `13,000,650` | `2.75x` | `6.77` | `18.65` | `3 / 17 / 19 / 21 / 26` | `29.4%` | `48.7%` | `59.3%` | `35.7%` | `18.7%` |
| `Sky-Control` | `0` | `0` | `0` | `0.00x` | `0.00` | `0.00` | `0 / 0 / 0 / 0 / 0` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |

Applicability-domain takeaway:
- Even under an ideal single/two-texture coherent workload (`CoherentOpaque-KTX2`: `100.0%` waves have `K<=2`, `11.54x` fewer atomics) and clean asset scenes (`ABeautifulGame-KTX2`: `77.0%` `K<=2`, `8.14x` fewer atomics), steady-clock shading time still regresses (`+5.95%..+14.18%` and `+8.53%..+9.09%`, below).
- Under multi-material architectural scenes (`Sponza-KTX2`: `29.7%` waves have `K>=8`, `p99=12`; `Diverse32-KTX2`: `35.7%` `K>=8`, `18.7%` `K>=16`, `p99=21`), the reduction loop itself executes up to `12..26` wave-sync iterations per call, compounding the regression (`+22.81%..+24.33%` steady-clock on `Sponza-KTX2`, `+6.04%` geomean on `Diverse32-KTX2`).

### 3-round ABBA shading time (`Path trace shading`, `dispatch_scope_ms`) (AC3)

Each round runs four serialized processes in `A1, B1, B2, A2` order (`A = wave-off`, `B = wave-on`). Statistical unit: `1` ABBA round (`mean(B1, B2) / mean(A1, A2)`), with exact Student-t 95% confidence interval (`df = 2`, `t_crit = 4.3027`) on log-ratio.

| Case | Round 0 (`A1 / B1 / B2 / A2` ms; paired `%`) | Round 1 (`A1 / B1 / B2 / A2` ms; paired `%`) | Round 2 (`A1 / B1 / B2 / A2` ms; paired `%`) | Grand `A` / `B` (ms) | Geomean `%` (95% CI) | Median `%` |
| --- | --- | --- | --- | --- | --- | --- |
| `CoherentOpaque-KTX2` | `14.3964 / 6.9543 / 7.0128 / 6.3162` (`-32.57%`*) | `6.1486 / 6.8980 / 7.1310 / 6.1377` (`+14.18%`) | `6.5666 / 6.7359 / 7.0510 / 6.4457` (`+5.95%`) | `7.6685 / 6.9638` | `-6.56%` (`[-53.96%, +89.65%]`) | `+5.95%` |
| `ABeautifulGame-KTX2` | `4.0953 / 1.8827 / 1.8738 / 1.7086` (`-35.28%`*) | `1.7192 / 1.8679 / 1.8755 / 1.7121` (`+9.09%`) | `1.7202 / 1.8813 / 1.8771 / 1.7429` (`+8.53%`) | `2.1164 / 1.8764` | `-8.49%` (`[-56.56%, +92.78%]`) | `+8.53%` |
| `Sponza-KTX2` | `32.7987 / 18.2660 / 18.0999 / 14.5253` (`-23.16%`*) | `15.3204 / 18.4745 / 18.4479 / 14.3758` (`+24.33%`) | `14.2100 / 17.8803 / 17.7317 / 14.7867` (`+22.81%`) | `17.6695 / 18.1501` | `+5.48%` (`[-46.64%, +108.50%]`) | `+22.81%` |
| `Diverse32-KTX2` | `10.3688 / 10.5478 / 10.8316 / 9.9867` (`+5.03%`) | `10.3308 / 10.7738 / 10.5965 / 10.1708` (`+4.24%`) | `9.7136 / 11.0203 / 10.6234 / 10.1607` (`+8.90%`) | `10.1219 / 10.7322` | **`+6.04%`** (`[+0.05%, +12.38%]`) | `+5.03%` |
| `Sky-Control` | `0.0941 / 0.1047 / 0.1051 / 0.0947` (`+11.08%`) | `0.0944 / 0.1046 / 0.1046 / 0.0940` (`+11.06%`) | `0.0941 / 0.1043 / 0.1046 / 0.0940` (`+10.99%`) | `0.0942 / 0.1046` | **`+11.05%`** (`[+10.93%, +11.16%]`) | `+11.06%` |

`*` Round 0 `A1` on the first three cases was executed while the GPU was ramping out of an idle P-state (`A1` is ~`2.3x` slower than `A2`, `R1`, and `R2`), as isolated in the baseline drift table below.

Full `PathTrace` pass timings (`pass_ms`) follow the same pattern:
- `CoherentOpaque-KTX2`: `R0 -33.00%` (cold `A1`), `R1 +10.26%`, `R2 +5.59%`, median `+5.59%`, geomean `-7.95%` (`[-53.62%, +82.71%]`).
- `ABeautifulGame-KTX2`: `R0 -27.45%` (cold `A1`), `R1 +5.58%`, `R2 +5.18%`, median `+5.18%`, geomean `-6.95%` (`[-45.53%, +58.94%]`).
- `Sponza-KTX2`: `R0 -22.00%` (cold `A1`), `R1 +23.69%`, `R2 +21.40%`, median `+21.40%`, geomean `+5.41%` (`[-44.87%, +101.55%]`).
- `Diverse32-KTX2`: `R0 +4.08%`, `R1 +3.85%`, `R2 +7.72%`, median `+4.08%`, geomean `+5.20%` (`[-0.03%, +10.71%]`).
- `Sky-Control`: `R0 +2.06%`, `R1 -0.81%`, `R2 +0.12%`, median `+0.12%`, geomean `+0.45%` (`[-3.12%, +4.15%]`) (pass dominated by non-shading overhead; `dispatch_scope_ms` isolates the `+11.05%` shader regression).

### Baseline drift (reported separately from paired delta)

| Case | Within-round `A2/A1` (`R0 / R1 / R2`) | Max abs within-round `A` drift | Within-round `B2/B1` (`R0 / R1 / R2`) | Round-to-round `A_r/A_0` (`R0 / R1 / R2`) | End-to-end `A` drift | `A` process span |
| --- | --- | --- | --- | --- | --- | --- |
| `CoherentOpaque-KTX2` | `-56.13% / -0.18% / -1.84%` | `56.13%` | `+0.84% / +3.38% / +4.68%` | `0.00% / -40.68% / -37.18%` | `-55.23%` | `134.56%` |
| `ABeautifulGame-KTX2` | `-58.28% / -0.42% / +1.32%` | `58.28%` | `-0.47% / +0.41% / -0.22%` | `0.00% / -40.88% / -40.33%` | `-57.44%` | `139.69%` |
| `Sponza-KTX2` | `-55.71% / -6.17% / +4.06%` | `55.71%` | `-0.91% / -0.14% / -0.83%` | `0.00% / -37.25% / -38.73%` | `-54.92%` | `130.81%` |
| `Diverse32-KTX2` | `-3.69% / -1.55% / +4.60%` | `4.60%` | `+2.69% / -1.65% / -3.60%` | `0.00% / +0.72% / -2.36%` | `-2.01%` | `6.75%` |
| `Sky-Control` | `+0.71% / -0.42% / -0.08%` | `0.71%` | `+0.37% / -0.05% / +0.28%` | `0.00% / -0.21% / -0.33%` | `-0.02%` | `0.78%` |

Separating baseline drift makes the physical behavior unambiguous:
1. On `Sky-Control` (max drift `0.71%`, `0` feedback calls) and `Diverse32-KTX2` (max drift `4.60%`), the 95% Student-t CI lies **strictly above `0%`** (`[+10.93%, +11.16%]` and `[+0.05%, +12.38%]`), establishing a statistically significant slowdown.
2. On `CoherentOpaque-KTX2`, `ABeautifulGame-KTX2`, and `Sponza-KTX2`, Round 0 `A1` suffered a cold P-state ramp (`-56%..-58%` within-round `A` drift) that distorted Round 0's paired average; in steady-clock Rounds 1 and 2 (within-round `A` drift `0.18%..6.17%`), **every single round regressed** (`+5.95%..+14.18%`, `+8.53%..+9.09%`, `+22.81%..+24.33%`).

## Root cause and conclusion

1. **Global `[MaximallyReconverges]` tax**: Attaching `[MaximallyReconverges]` to the monolithic path-tracing compute entry constrains compiler and hardware scheduling across the entire shader, costing **`+11.05%`** (`95% CI [+10.93%, +11.16%]`) on `Sky-Control` even when `recordTextureDemand` executes `0` times.
2. **Low baseline atomic pressure**: Because `withTextureFeedbackSampling` (`Shaders/Modules/ScenePathTypes.slang:80-85`) already subsamples feedback to 1-in-8 launch tiles, reducing per-lane atomics by `2.75x..11.54x` cannot overcome the entry-wide reconvergence penalty.
3. **Prior experiment consistency (2026-10-18, RTX 5070 Ti / driver `617.42`)**: The initial 4-process ABBA observed the same direction (`Opaque +16.6% / +36.5%`, `Mixed -1.8% / +28.1%`, `Sky +15.2% / +15.6%`).

Accordingly, `ScenePathTracePass.textureFeedbackWave` remains **default `false` and diagnostic-only**.
