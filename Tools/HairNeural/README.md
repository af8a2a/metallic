# Metallic Neural Hair MS — Offline 64-Bounce CUDA MC Generator & Full-Gamut Trainer

This folder contains the offline data generation, full-gamut neural training, and `.nmmlp.bin`
verification pipeline for Metallic's **Neural Hair Multiple Scattering (Hair MS)** system
(Chiang et al. 2016 BCSDF volumetric multiple scattering, shipped as self-describing `.nmmlp.bin`
v1 assets across 3 Pareto quality profiles for both `VK_NV_cooperative_vector` FP16 and Portable
HFMA2 backends via `Shaders/Modules/NeuralMlp16x8.slang`).

## Files

- `GenerateHairDataset.cu`: Unbiased 64-bounce CUDA 3D volumetric hair Monte Carlo path tracer
  (Woodcock delta tracking + ratio tracking over `8x8x8` local-majorant DDA macro-grids on `64^3`
  hair volumes, exact Chiang et al. 2016 fiber BCSDF importance sampling with $\eta = 1.55$,
  cuticle tilt $\alpha = 2^\circ$, deterministic Lebedev-14 degree-5 spherical optical context
  $(\tau_{\text{up}}, \tau_{\text{down}}, \tau_{\text{avg}})$, **Schema v4.2** signed back-ray
  transmittance (`f3`), damped total light optical depth (`f5`), non-vanishing skull-umbra margin
  (`f6`), hair-only near-field fraction (`f7`), and $S_3$-symmetric bounce-1 environment ratios).
  Supports dual-mode compilation (VS2026 MSVC + CUDA NVRTC Driver API, or standard `nvcc`) and
  runs 5 mandatory physics self-tests before writing any dataset:
  1. White-furnace conservation ($\sigma_a = 0$ at $\tau \in \{1, 4, 16\} \implies \Psi_{\text{env}} = (1, 1, 1)$)
  2. Optically thin limit ($\tau = 0.01 \implies \Phi_{\text{ms}} \to 0,\; r_{\text{env,ss}} > 0.95$)
  3. Melanin monotonicity (`Silver > Blonde > Auburn > Brown > Black`)
  4. High-$\tau$ achromatic neutrality ($\tau = 10$, equal RGB transmittance $\implies$ zero channel spread)
  5. Exact $S_3$ RGB channel-permutation equivariance on the 8D target vector (`maxErr < 1e-3`)

  Synthesizes `80` procedural 3D hair volumes across 4 geometric archetypes (`45%` Scalp Shell
  with solid head+neck+shoulders bust, 50% downward drape + 50% swept-back ponytail scalp; `25%`
  Flowing Curtain; `15%` Compact Dense Ponytail Cylinder; `15%` Clump Bundles / Calibration Slabs)
  with stratified query sampling (`82%` camera-visible first hits, `12%` deep dense interior, `6%`
  wispy tips), `35%` backlit rim light cone enrichment, and 10 full-gamut material categories
  (`--gamut full`, default):
  - `0..4`: 5 natural melanin presets (`Blonde`, `Auburn`, `Brown`, `Black`, `Silver`)
  - `5`: Continuous natural melanin (`50%` Chiang/d'Eon + `50%` Metallic RTXCR normalized melanin)
  - `6`: Exact white-furnace lossless hair ($\sigma_a = 0$, up to 256 bounces without RR bias)
  - `7`: Achromatic neutral gray & high-albedo platinum silver ($T_0 \in [0.12, 0.999]$, all scenes & depths)
  - `8`: Metallic hero dyed presets (`PlatinumSilver`, `SakuraRose`, `MidnightBlue`, `CrimsonWine`, `Emerald`, `Violet`, `Gold`)
  - `9`: Independent full-RGB transmittance cube $[0.02, 1.0]^3$ + vivid saturated primaries/secondaries

- `TrainHairNeuralMs.py`: PyTorch trainer and zero-dependency stdlib `.nmmlp.bin` v1 verifier for
  the unified `16 -> (H x L) -> 8` ReLU + `Exp3` (`exp(clamp(z, -10, 6) - 3)`) MLP across 3 Pareto
  profiles (`Perf 2x16`, `Balanced 2x32`, `Quality 4x64`).

## Full-Gamut Dyed & White-Furnace Retraining Design

Legacy melanin-only weights (`flags == 0`) were trained solely on the narrow eumelanin/pheomelanin
curve ($T_R \ge T_G \ge T_B$), causing severe hue shift on dyed/silver hair and forcing a `3x`
per-channel eumelanin manifold projection fallback at runtime. Phase 3 resolves both accuracy and
cost simultaneously without changing shaders, ABI, or binary layout:

1. **Exact $S_3$ Channel-Equivariant Block-Tied Architecture (`--arch equivariant`, default for `--gamut full`)**:
   - In Chiang 2016 hair multiple scattering (constant $\eta = 1.55$, no fluorescence), the RGB
     scattering channels $(\Phi_{\text{ms},c}, \Psi_{\text{env},c})$ are strictly wavelength-independent
     functions of $(g, T_c)$, while $(r_{\text{up}}, r_{\text{env,ss}})$ are strictly $S_3$-invariant
     functions of $(g, \{T_R, T_G, T_B\})$.
   - Every hidden layer of width $H \in \{16, 32, 64\}$ is partitioned into 3 weight-tied
     per-channel blocks of width $K = H / 4$ (with zero cross-channel connections) plus a shared
     pure-geometry backbone of width $S = H / 4$: $H = 3K + S$.
   - The output layer reads $(\Phi_{\text{ms},c}, \Psi_{\text{env},c})$ exclusively from $(h_c, h_S)$
     with identical weights across $c \in \{R, G, B\}$, and pools $(r_{\text{up}}, r_{\text{env,ss}})$
     symmetrically over $\frac{1}{3}(h_R + h_G + h_B)$ and $h_S$.
   - At export, `dense_layers()` materializes standard dense FP32 weight matrices `(16 -> H -> ... -> H -> 8)`
     into `.nmmlp.bin` (verified to `< 5e-6` roundtrip diff). This algebraically guarantees:
     - **Zero chromatic cross-talk** on arbitrary dyed hues (`SakuraRose`, `MidnightBlue`, `Emerald`, etc.)
     - **Bit-exact $S_3$ permutation equivariance** (`phiSymMAE = 0.00000`, `psiSymMAE = 0.00000`)
     - **Zero achromatic channel spread** on `PlatinumSilver` and `WhiteFurnace` across all of $\mathbb{R}^{16}$
     - **Single-pass GPU inference** at full CoopVec speed (`flags |= kHairNeuralFlagFullGamut`)
2. **Global White-Furnace & Deep-Occlusion OOD Consistency**:
   - Enforces $\Psi_{\text{env}} \le 1.05$ over both training batches and synthetic probes spanning
     the full 16D optical-depth hypercube.
   - Anchors mismatched collider-interior queries ($\tau_{\text{avg}} \in [6, 12]$ paired with low
     DSM $\tau_{\text{light}} \in [0, 4]$) in bounded decoded radiance space against the model's own
     physically consistent $\tau_{\text{light}} \ge \tau_{\text{avg}}$ prediction, preventing ReLU
     `exp()` extrapolation spikes.
3. **Backward-Compatible `kHairNeuralFlagFullGamut` Runtime Flag**:
   - Full-gamut weights set `metadata.flags = 1` (`kHairNeuralFlagFullGamut`), propagated by
     `StrandPass.cpp` to `StrandParameters::neuralFlags` bit 2 (`4u`).
   - `NativeStrands.slang` runs single-pass inference across all hair colors when bit 2 is set,
     while preserving the legacy `3x` eumelanin manifold fallback whenever loading older `flags == 0`
     weights.

## Reproducing Dataset Generation, Training, and Verification

Keep all temporary build outputs, raw `.bin` datasets, virtual environments, and logs outside the
repository (for example under `%SCRATCH%`).

### 1. Build & Run the CUDA Monte Carlo Generator (Windows x64, RTX 5060 `sm_120`)

Using VS2026 MSVC + CUDA 13.3 NVRTC Driver API (recommended on VS2026 toolchains):

```cmd
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cl /nologo /TP /O2 /EHsc /std:c++17 /wd4819 /I"%CUDA_PATH%\include" ^
    Tools\HairNeural\GenerateHairDataset.cu ^
    /Fe:"%SCRATCH%\GenerateHairDataset.exe" /Fo:"%SCRATCH%\GenerateHairDataset.obj" ^
    /link /LIBPATH:"%CUDA_PATH%\lib\x64" cuda.lib nvrtc.lib

"%SCRATCH%\GenerateHairDataset.exe" ^
    --kernel-src Tools\HairNeural\GenerateHairDataset.cu ^
    --gamut full --scenes 80 --queries-per-scene 4096 --paths 1024 ^
    --out "%SCRATCH%\hair_ms_v4_fullgamut.bin"
```

Alternatively, with `nvcc` on supported host compilers:

```cmd
nvcc -O3 -std=c++17 -arch=sm_120 -o "%SCRATCH%\GenerateHairDataset.exe" Tools\HairNeural\GenerateHairDataset.cu
"%SCRATCH%\GenerateHairDataset.exe" --gamut full --scenes 80 --queries 4096 --paths 1024 --out "%SCRATCH%\hair_ms_fullgamut.bin"
```

### 2. Train & Export All 3 `.nmmlp.bin` Full-Gamut Profiles (FP32 + STE-FP16 QAT)

```powershell
& "$env:SCRATCH\.venv-ml\Scripts\python.exe" -u Tools\HairNeural\TrainHairNeuralMs.py `
    --dataset "$env:SCRATCH\hair_ms_fullgamut.bin" `
    --profile all --gamut full --arch equivariant `
    --epochs 120 --batch-size 4096 --lr 4e-3 --ood-weight 1.5 `
    --out-dir Asset\Strands\HairNeural `
    --metrics-out "$env:SCRATCH\hair_ms_equivariant_metrics.json"
```

### 3. Verify Shipped `.nmmlp.bin` Assets (Pure Stdlib, No PyTorch Required)

```powershell
.\Tools\RunPython3.cmd -B Tools\HairNeural\TrainHairNeuralMs.py --verify Asset\Strands\HairNeural\HairMs_Perf.nmmlp.bin
.\Tools\RunPython3.cmd -B Tools\HairNeural\TrainHairNeuralMs.py --verify Asset\Strands\HairNeural\HairMs_Balanced.nmmlp.bin
.\Tools\RunPython3.cmd -B Tools\HairNeural\TrainHairNeuralMs.py --verify Asset\Strands\HairNeural\HairMs_Quality.nmmlp.bin
```

## Self-Describing Binary Format (`.nmmlp.bin` v1)

All shipped assets under `Asset/Strands/HairNeural/*.nmmlp.bin` use little-endian `"NMML"` v1 with
a 96-byte header (`32 B` prefix + `64 B` metadata):

1. **`HairNeuralMlpFileHeader` (`32` bytes, offset `0..31`)**:
   - `uint32 magic = 0x4C4D4D4E` (`"NMML"`)
   - `uint32 version = 1`
   - `uint32 inputDim = 16`
   - `uint32 hiddenDim` (`16`, `32`, `48`, or `64`)
   - `uint32 hiddenLayerCount` (`2`, `3`, or `4`)
   - `uint32 outputDim = 8`
   - `uint32 layerCount = hiddenLayerCount + 1`
   - `uint32 metadataBytes = 64`
2. **`HairNeuralMlpMetadataV1` (`64` bytes, offset `32..95`)**:
   - `uint32 featureSchemaVersion = 4` (Schema v4.2; runtime loader remains backward-compatible with `v2` & `v3`), `uint32 outputMode = 2` (`HairMultiScatterExp3`),
     `uint32 activationType = 0` (ReLU), `uint32 flags = 1` (`kHairNeuralFlagFullGamut`)
   - `float outputScale = 1.05` (`whiteFurnaceCap`), `float outputBias = 3.0` (`expShift`),
     `float logitMin = -10.0`, `float logitMax = 6.0`
   - `char materialTag[32]` (null-terminated ASCII profile tag)
3. **Layer Records (offset `96..EOF`)**:
   - `layerCount` sequential records: `[(hiddenDim, 16), (hiddenDim, hiddenDim) * (hiddenLayerCount - 1), (8, hiddenDim)]`.
   - Each record stores a 16-byte header `(outDim, inDim, weightCount, biasCount)`, FP32 row-major
     weights, and FP32 biases (finite and IEEE-754 FP16 representable).
   - Exact file size: `96 + layerCount * 16 + totalParams * 4` bytes.

Loaded at runtime by `Source/Runtime/Render/HairNeuralResources.cpp` into both Portable packed-FP16
and `VK_NV_cooperative_vector` (`INFERENCING_OPTIMAL_NV` FP16) GPU buffers.

## Shipped 3-Tier Full-Gamut Schema v4.2 Pareto Quality Profiles

All three profiles were trained identically on the `327,680`-sample 64-bounce CUDA Monte Carlo
Schema v4.2 full-gamut dataset (`80` procedural hair volumes across 4 archetypes x `4,096` queries
x `1,024` paths/query; `f3` headBacked `30.0%`, `f6` headLitBlocked `15.3%`; split-half MC noise
floor `0.00319` in `log1p(lum(Phi_ms))`; `wfPsiMax = 1.0000`; `0` non-finite; 50% pure-LSS Poisson
augmentation + light-invariance regularizer + outlier-robust skull-umbra loss), for `120` epochs
(`90` FP32 + `30` STE-FP16 QAT, AdamW `lr=4e-3 -> 1e-5` cosine, batch size `4096`), and evaluated
on `12` completely unseen hair volumes (`scenes [68..79]`, `49,152` queries).

| Profile | Asset (`Asset/Strands/HairNeural/`) | Topology (`3K+S`) | Unique / Exported Params | File Bytes | Unseen Joint PSNR (CoopVec FP16) | `Phi_ms` PSNR | `Psi_env` PSNR | Unseen HDR PSNR | Pure-LSS Val PSNR | FP16 Δ vs FP32 | CoopVec vs Portable | `wfRawMax` | `S3` Sym MAE | Collider OOD `maxPhi` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Perf`** | `HairMs_Perf.nmmlp.bin` | `2x16` (`3x4+4`) | `208` / `680` | `2,864 B` | `22.23 dB` | `28.62 dB` | `19.75 dB` | `28.00 dB` | `22.20 dB` | `-0.0014 dB` | `73.77 dB` | `1.0217` | `0.00000` | `0.1156` |
| **`Balanced`** *(Default)* | `HairMs_Balanced.nmmlp.bin` | `2x32` (`3x8+8`) | `508` / `1,864` | `7,600 B` | `24.62 dB` | `30.13 dB` | `22.27 dB` | `30.27 dB` | `24.56 dB` | `+0.0021 dB` | `73.70 dB` | `1.0217` | `0.00000` | `0.1193` |
| **`Quality`** | `HairMs_Quality.nmmlp.bin` | `4x64` (`3x16+16`) | `2,996` / `14,088` | `56,528 B` | `27.02 dB` | `33.68 dB` | `24.50 dB` | `32.95 dB` | `26.85 dB` | `+0.0014 dB` | `73.68 dB` | `1.0277` | `0.00000` | `0.1612` |

### Per-Category Unseen HDR PSNR & Achromatic Neutrality (CoopVec FP16, Schema v4.2)

| Profile | Blonde | Auburn | Brown | Black | Silver | Continuous | WhiteFurnace (`maxSpread`) | Achromatic (`maxSpread`) | MetallicDyed | IndependentRGB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Perf` (`2x16`)** | `30.82 dB` | `31.38 dB` | `30.90 dB` | `31.31 dB` | `26.88 dB` | `30.18 dB` | `23.93 dB` (`0.0000`) | `26.64 dB` (`0.0000`) | `27.00 dB` | `28.01 dB` |
| **`Balanced` (`2x32`)** | `32.08 dB` | `32.43 dB` | `31.94 dB` | `31.79 dB` | `29.24 dB` | `31.75 dB` | `26.85 dB` (`0.0000`) | `29.11 dB` (`0.0000`) | `29.11 dB` | `30.48 dB` |
| **`Quality` (`4x64`)** | `35.32 dB` | `34.71 dB` | `34.02 dB` | `33.06 dB` | `30.92 dB` | `34.64 dB` | `30.76 dB` (`0.0000`) | `31.74 dB` (`0.0000`) | `31.78 dB` | `32.94 dB` |

### Real-Time GPU & Vulkan Validation Verification (RTX 5060)

- **Vulkan Validation RHI Tests** (`MetallicRHITestsGroomFur.exe --rhi-validation --rhi-require-all`):
  - `native_strand_neural_multiple_scattering`: **PASS** (Schema v4.2 + legacy v2 roundtrip, `signedBack`, warp-uniform Rim Neural MS, `splitErr = 0.000000`, HDR CoopVec/Portable parity **`78.15 / 75.84 / 74.25 dB`**)
  - `native_strand_lss_soft_shadows`: **PASS** (Blackwell hardware LSS soft-sun shadows + spatio-temporal edge-stopping filter + dynamic camera anti-ghosting + `lssShadow` debug view)
  - `native_strand_neural_online_finetune`: **PASS** (`VK_NV_cooperative_vector` training enabled, 8-step full-GPU zero-readback Bounce-0 LSS PT online adaptation + Voronoi replay + hot weight swap + `.nmmlp.bin` export/reload)
- Interactive showcase: `MetallicGroomSample --neural-lss` (`groom-realtime-strands-neural-lss`); offline 1080p verification: `MetallicGroomSample --test-neural-online <dir>`.

> *Note: The 1080p throughput & PT comparison tables below were captured on the prior Schema v2 baseline; re-run `--benchmark-neural` / `--compare-neural-pt` / `--test-neural-online` to refresh 1080p timings for Schema v4.2.*

#### 1. Backend Throughput (`MetallicGroomSample --benchmark-neural`)

| Configuration | Backend | Optical LUT Bake | `StrandLightingActive` | Total `Fiber` Pass | CoopVec Speedup | 8-Bit Parity vs Portable |
|---|---|---:|---:|---:|---:|---:|
| `DualScattering` (Baseline) | Analytic | `0.00 ms` | `3.10 ms` | `3.66 ms` | — | — |
| `Neural Perf (2x16)` | Portable / **CoopVec** | `0.38 ms` | `5.73 ms` / **`3.81 ms`** | `7.32 ms` / **`5.41 ms`** | **`1.50x`** | `63.18 dB` |
| `Neural Balanced (2x32)` | Portable / **CoopVec** | `0.38 ms` | `8.94 ms` / **`3.57 ms`** | `10.42 ms` / **`5.12 ms`** | **`2.50x`** | `60.52 dB` |
| `Neural Quality (4x64)` | Portable / **CoopVec** | `0.38 ms` | `41.82 ms` / **`5.39 ms`** | `43.55 ms` / **`7.02 ms`** | **`7.77x`** | `60.04 dB` |
| `SplitCompare Quality` (`Blonde / Silver / Sakura / Midnight`) | **CoopVec (1-Pass)** | `0.38 ms` | `4.51 / 4.56 / 4.61 / 4.78 ms` | `6.06 / 6.17 / 6.15 / 6.34 ms` | 1-pass across all colors | `0` greenish pixels on Silver |

#### 2. Ground-Truth Alignment vs 128-spp / 24-Bounce Hardware LSS Path Tracing (`MetallicGroomSample --compare-neural-pt`)

Evaluated on identical rest-pose `ChestnutLob` geometry (`240,271` exact `Strands.counts` hair pixels),
photometrically matched studio lighting, fixed `EV100 = 0.0` + `ACES2`, against linear FP32
`32 x 4 = 128 spp`, `maxDepth = 24` Hardware LSS Path Tracing (`6.11–9.33 s` GPU per color):

| Preset | LSS PT Ref Mean RGB | `DualScattering` PSNR / MAE / $\Delta L$ / $\Delta C$ | **`Neural Balanced` (`2x32` CoopVec)** PSNR / MAE / $\Delta L$ / $\Delta C$ | **`Neural Quality` (`4x64` CoopVec)** PSNR / MAE / $\Delta L$ / $\Delta C$ | `Fiber` Pass (`Dual / Bal / Qual`) |
|---|---|---|---|---|---|
| **`HoneyBlonde`** | `[0.290, 0.184, 0.111]` | `17.11 dB` / `0.0962` / `-1.22` / `-4.62` | **`17.66 dB` (`+0.55`)** / `0.0869` / **`+0.25`** / **`+0.56`** | `17.33 dB` (`+0.22`) / `0.0889` / `-2.32` / `-3.64` | `3.62 / 5.10 / 6.03 ms` |
| **`PlatinumSilver`** | `[0.427, 0.431, 0.448]` | `15.47 dB` / `0.1364` / `-0.52` / `+1.82` | **`15.76 dB` (`+0.29`)** / `0.1320` / **`+0.75`** / **`+0.12`** | `15.58 dB` (`+0.11`) / `0.1348` / `+2.42` / **`+0.07`** | `3.42 / 5.16 / 6.23 ms` |
| **`SakuraRose`** | `[0.523, 0.250, 0.377]` | `15.14 dB` / `0.1352` / `-2.54` / `+1.59` | **`15.61 dB` (`+0.47`)** / `0.1274` / **`+0.24`** / `-3.08` | `15.35 dB` (`+0.21`) / `0.1290` / **`-0.95`** / `+4.15` | `3.53 / 5.13 / 6.18 ms` |
| **`MidnightBlue`** | `[0.041, 0.163, 0.339]` | `17.22 dB` / `0.0862` / `-0.73` / `-2.50` | **`17.73 dB` (`+0.51`)** / `0.0790` / **`-0.19`** / `+2.72` | `17.50 dB` (`+0.28`) / `0.0803` / `-1.40` / **`-0.84`** | `3.43 / 5.13 / 6.05 ms` |
| **4-Color Average** | — | `16.24 dB` / `0.1135` | **`16.69 dB` (`+0.45`)** / **`0.1063` (`-6.3%`)** | **`16.44 dB` (`+0.20`)** / `0.1083` (`-4.6%`) | `3.50 / 5.13 / 6.12 ms` |

#### 3. Animal Fur Showcases (`groom-fur-library` & `groom-orange-tabby-neural`)

Two built-in `"Material LookDev"` fur showcases exercise the same single-pass $S_3$-equivariant
Neural MS backend on dense `RTXCRFarField` animal fur coats, using generic multi-view opaque-DOM
visual-hull solid-body carving in `StrandOpticalContext.slang` (when human head colliders are
absent) and exact single-bounce diffuse-lobe albedo equivalence (`diffuseReflectionWeight`):

- **`groom-fur-library`** (*zero external assets*, regenerated via `python Tools/BuildGroomFurLibrary.py`):
  3x2 studio gallery of 6 procedural native-strand fur spheres (`84,000` strands / `252,000`
  segments, 8 `RTXCRFarField` materials: `ArcticFoxWhite`, `RedFoxCopper` + ivory ruff,
  `GoldenRetriever`, `SableMinkBlack`, `SnowLeopardRosette` 2-material coat, `SakuraPlushPink`).
  Launch interactively with `MetallicGroomSample --fur-gallery`.
- **`groom-orange-tabby-neural`** (*requires optional `Tools/FetchOrangeTabby.py` asset*):
  `327,680`-strand (`983,040`-segment) short-coat tabby cat across 8 `RTXCRFarField` coats on the
  walnut Bogu shelf with `SplitCompare` support. Launch interactively with `MetallicGroomSample --fur-tabby`.
- **`groom-orange-tabby-neural-lumen`** (*requires optional `Tools/FetchOrangeTabby.py` asset*):
  Same `327,680`-strand Orange Tabby scene paired with full **HWRT Lumen GI**
  (`Pipelines/Samples/groom_realtime_strands_hwrt_lumen.metallic_graph.json`: Standard Triangles
  `SceneAccelerationStructurePass`, opt-in multi-slab `autoGenerateCards: true` in
  `LumenSurfaceCachePass` creating `144` cards across `12` meshes inside a `512x512` / `32px` atlas
  with zero offline Embree bakes, multi-bounce HWRT `LumenRadiosityPass`, camera-centered
  `64^3 x 2` `LumenRadianceCachePass`, HWRT `LumenTranslucencyVolumePass`, `LumenReSTIRGatherPass`
  opaque GI, `LumenShortRangeAOPass`, and VSM spot shadows). Launch interactively with
  `MetallicGroomSample --fur-tabby-lumen`.
- Headless 1080p capture & timing (`MetallicGroomSample --capture-fur <dir>` [--fur-debug]):

| Showcase (`1920x1080`, RTX 5060 CoopVec FP16) | Strands / Segments | `DualScattering` (`Total / Fiber`) | **`Neural Balanced`** (`Total / Fiber / Active`) | **`Neural Quality`** (`Total / Fiber / Active`) |
|---|---:|---:|---:|---:|
| **`groom-fur-library`** *(static cached LUT)* | `84,000` / `252,000` | `7.60 / 4.43 ms` | **`9.65 / 5.75 / 5.12 ms`** (`>103 FPS`) | `10.29 / 6.88 / 6.37 ms` |
| **`groom-orange-tabby-neural`** *(live `0.48 ms` LUT)* | `327,680` / `983,040` | `16.43 / 4.76 ms` | **`17.50 / 6.16 / 5.06 ms`** (`+0.92 ms`) | `18.52 / 7.41 / 6.16 ms` |

#### 4. Orange Tabby 327K Fur Alignment: IBL + Sky Probe vs HWRT Lumen GI against 128-spp / 24-Bounce Hardware LSS Path Tracing (`MetallicGroomSample --compare-fur-pt`)

Evaluated on `OrangeTabbyBogu.metallic_scene.json` (`295,470` exact `Strands.counts` fur pixels;
`524,800` `catRoi` pixels covering the cat + walnut Bogu shelf + limewash plaster wall; `8`
`RTXCRFarField` materials, rest pose, `1920x1080`, `EV100 = 0.0` + `ACES2`, photometrically matched
spot lighting) against linear FP32 `32 x 4 = 128 spp`, `maxDepth = 24` Hardware LSS Path Tracing:

- **IBL + External Sky-Probe Mode** (`groom-orange-tabby-neural`): uses the cached 4-tile
  upper-hemisphere sky-probe depth baker (`4 x 64x64`, `64 KB`, `0.000 ms` per frame when cached;
  `0` primitives / `macroSkyVis = 1.0` on open studio scenes so `--compare-neural-pt` remains
  bit-exact at `16.69 / 16.44 dB`).
- **HWRT Lumen GI Mode** (`groom-orange-tabby-neural-lumen`): replaces cool white `WhiteStudio02`
  IBL with physically shadowed multi-bounce warm walnut/limewash indirect radiance via HWRT
  `SurfaceCache` (`0.002 ms`) + `Radiosity` (`0.075 ms`) + `RadianceCache` (`0.202 ms`) +
  `TranslucencyVolume` (`0.600 ms`) + `ReSTIR Gather` (`1.71 ms`) + `Temporal` (`0.87 ms`) =
  **`3.46–3.61 ms` total Lumen GI** (`Fiber` overhead `+0.06 / +0.94 / +0.56 ms` via per-pixel RC
  caching; VSM `Shadows` optimized from `17.7–18.1 ms` down to **`4.12–4.37 ms`** via local-PCF
  filter-mode/celestial/point-light shader specialization, 4-corner local PCF footprint marking in
  `ReceiverMarking.slang`, and uniform-descriptor same-page `vsmFilterLocalSpotPCF` in
  `ShadowFiltering.slang`, cutting `VSM view mark` `9.3 -> 1.55 ms` and `VSM one-pass projection`
  `8.0 -> 2.28 ms` with bit-identical shadow quality).

| Mode (Photometric, `1920x1080`, CoopVec FP16) | `furOnly` PSNR / MAE | Fur Lab $\Delta L$ / $\Delta a$ / $\Delta b$ / $\Delta C$ / $\Delta E$ | `catRoi` (`524K` px) | `Bogu` Shelf/Wall | `Face` / `Body` / `Dark` Fur | `Fiber` / `Lumen GI` / `Shadows` / `Total` |
|---|---|---|---:|---:|---|---:|
| IBL `DualScattering` | `16.18 dB` / `0.1189` | `+6.27` / `-1.25` / `-3.04` / `-3.34` / `16.48` | `14.47 dB` | `12.97 dB` | `14.77` / `16.46` / `13.54 dB` | `3.36` / `0.00` / `0.00` / `13.65 ms` |
| IBL `Neural Balanced` (`2x32`) | `15.95 dB` / `0.1238` | `+7.24` / `-2.45` / `-4.39` / `-4.98` / `17.24` | `14.38 dB` | `12.97 dB` | `15.59` / `15.98` / `13.99 dB` | `5.23` / `0.00` / `0.00` / `14.99 ms` |
| IBL `Neural Quality` (`4x64`) | `16.27 dB` / `0.1167` | `+4.96` / `-1.85` / `-4.74` / `-5.11` / `16.30` | `14.50 dB` | `12.98 dB` | `14.95` / `16.52` / `14.58 dB` | `6.55` / `0.00` / `0.00` / `16.38 ms` |
| **Lumen GI `DualScattering`** | **`18.55 dB` (`+2.37`)** / `0.0895` | **`+0.06`** / **`-0.22`** / **`-2.12`** / **`-2.08`** / **`13.53`** | **`18.85 dB` (`+4.38`)** | **`19.28 dB` (`+6.31`)** | `15.66` / `19.33` / `18.29 dB` | `3.42` / `3.48` / **`4.34`** / **`21.53 ms`** |
| **Lumen GI `Neural Balanced`** | **`17.59 dB` (`+1.64`)** / `0.1016` | `+3.11` / `-1.94` / `-4.51` / `-4.90` / `14.90` | **`18.25 dB` (`+3.87`)** | **`19.28 dB` (`+6.31`)** | **`16.29`** / `17.84` / `17.44 dB` | `6.17` / `3.46` / **`4.37`** / **`24.57 ms`** |
| **Lumen GI `Neural Quality`** | **`17.95 dB` (`+1.68`)** / `0.0948` | **`+0.50`** / `-1.30` / `-4.99` / `-5.13` / **`13.98`** | **`18.48 dB` (`+3.98`)** | **`19.29 dB` (`+6.31`)** | `15.47` / `18.56` / **`18.74 dB`** | `7.11` / `3.61` / **`4.12`** / **`25.22 ms`** |

Under authored sample settings (`strandVariation = 0.24`), Lumen GI reaches **`18.02 dB` (`MAE 0.0937`,
$\Delta L = -0.04$, `Dark` `18.98 dB`, `catRoi` `18.53 dB`)** on `Neural Quality`, **`17.72 dB`
(`Face` `16.35 dB`, `catRoi` `18.33 dB`)** on `Neural Balanced`, and **`18.60 dB` (`catRoi` `18.89 dB`)**
on `DualScattering`. Notice that adding warm multi-bounce BoguShelf GI eliminates the `+5.0..+7.2`
Lab lightness bias (`+4.96 -> +0.50` on `Neural Quality`, `+6.27 -> +0.06` on `Dual`), cuts perceptual
$\Delta E$ by `2.3–3.0` units, lifts shadowed fur (`Dark`) by **`+4.16 dB`** (`Neural Quality` `18.74 dB`
beats `Lumen Dual` `18.29 dB` by `+0.45 dB`), and lifts sunlit face fur (`Neural Balanced` `16.29 dB`
beats `Lumen Dual` `15.66 dB` by `+0.63 dB`), while `BoguShelf` walnut/limewash jumps **`+6.31 dB`**.
The remaining `-4.9` $\Delta b$ / $\Delta C$ chroma gap between Neural MS (`RTXCRChiang`-trained MLP)
and `RTXCRFarField` LSS PT on the cream/orange chest stems from `HairFarFieldBCSDF` omitting `TRRT+`
and using `exp(-3.75 * sigmaA)` TRT absorption rather than Chiang's multi-bounce curve.
