# Metallic EVNCS — Offline Cloud Monte Carlo Generator & Neural Shading Trainer

This folder contains the offline data generation, neural training, and v2 asset packaging pipeline
for Metallic's **Environmental Volumetric Neural Cloud Shading (EVNCS)** system (HPG 2026 dual-head
direct/indirect solar multi-scattering and directional zenith/horizon/ground environment transfer,
shipped as self-describing `.mcncloud.bin` v2 assets across 3 Pareto quality profiles).

## Files

- `GenerateCloudDataset.cu`: Unbiased CUDA 3D volumetric cloud Monte Carlo path tracer
  (Woodcock delta tracking + ratio tracking over `16x8x16` local-majorant DDA grids,
  exact 3-lobe Mie+HG inverse-CDF phase sampling with $\omega_0 = 0.999$, physical droplet
  absorption Russian roulette from bounce 16 up to 768 bounces).
  Synthesizes 60 diverse 3D heterogeneous cloud volumes (`128x64x128`) spanning 6 physical
  archetypes:
  1. Fair-weather broken cumulus (flat base, billowing cauliflower tops, Worley erosion)
  2. Towering cumulus & cumulonimbus anvils ($\sigma_t \cdot H \in [35, 200]$)
  3. Stratocumulus & cellular cloud decks
  4. Thin wispy cumulus / altocumulus / translucent edges ($\sigma_t \cdot H \in [0.2, 6]$)
  5. Thick overcast & heterogeneous stratus slabs ($\sigma_t \cdot H \in [10, 200]$)
  6. Isolated 3D voxel hero cloud billows (finite 3D AABB, open sky on all 6 faces)
- `TrainCloudNeuralShading.py`: PyTorch trainer, `.mcncloud.bin` v1/v2 verifier, and v1-to-v2
  converter for the configurable EVNCS MLP defaulting to **`2x32`** (`16 -> 32 -> 32 -> 8`, ReLU +
  `Exp3(z) = exp(clamp(z, -12, 8) - 3)`, `1,864` parameters, `3.64 KiB` FP16; configurable via
  `--hidden-dim` in `{16, 32, 48, 64}` and `--hidden-layers` in `[1..6]`). Supports HPG 2026
  dual-head `log1p` MSE, directional environment transfer loss, randomized physical-sky HDR loss
  (noon / golden hour / twilight / overcast / moonlit / white-furnace), white-furnace conservation
  regularization, final FP16 QAT fine-tuning, FP32/Portable-FP16/CoopVec-FP16 parity validation,
  and byte-exact `.mcncloud.bin` v2 export + round-trip verification.

## Reproducing the Dataset, Training, and v2 Packaging

All temporary executables, raw datasets, virtual environments, and logs should be kept outside
the repository (for example under a scratch directory `%SCRATCH%`).

### 1. Build & Run the CUDA Monte Carlo Generator (Windows x64, RTX 5060 `sm_120`)

```cmd
call "E:\VS2026\VC\Auxiliary\Build\vcvars64.bat"
nvcc -O3 -std=c++17 -arch=sm_120 -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH ^
    -Xcompiler /utf-8 -Xcompiler /D_CRT_SECURE_NO_WARNINGS ^
    -o "%SCRATCH%\GenerateCloudDataset.exe" ^
    Tools\CloudNeural\GenerateCloudDataset.cu

"%SCRATCH%\GenerateCloudDataset.exe" ^
    --scenes 60 --queries-per-scene 12800 --paths 1024 ^
    --out "%SCRATCH%\evncs_dataset.bin"
```

### 2. Train & Export `.mcncloud.bin` v2 Assets

```powershell
# Default Balanced profile (2x32 -> 7,632 B v2):
& "$env:SCRATCH\.venv-ml\Scripts\python.exe" Tools\CloudNeural\TrainCloudNeuralShading.py `
    --dataset "$env:SCRATCH\evncs_dataset.bin" `
    --output Asset\Atmosphere\CloudNeural\EnvironmentalCloudMlp.mcncloud.bin `
    --metrics-out "$env:SCRATCH\training_metrics_2x32.json" `
    --hidden-dim 32 --hidden-layers 2 `
    --epochs 90 --qat-epochs 15 --batch-size 4096 --lr 3e-3

# Performance profile (2x16 -> 2,896 B v2):
#   --hidden-dim 16 --hidden-layers 2 --output Asset\Atmosphere\CloudNeural\EnvironmentalCloudMlp_Perf.mcncloud.bin
# Quality profile (4x64 -> 56,560 B v2):
#   --hidden-dim 64 --hidden-layers 4 --output Asset\Atmosphere\CloudNeural\EnvironmentalCloudMlp_Quality.mcncloud.bin
```

Custom cloud microphysics (e.g., cirrus ice crystals or dust aerosols) can be embedded directly in
v2 metadata via `--microphysics-tag`, `--single-scattering-albedo`, `--phase-weights W0 W1 W2`,
`--phase-g G0 G1 G2`, `--exp-shift`, `--logit-min`, `--logit-max`, and `--white-furnace-cap`.

### 3. Convert Legacy v1 Weights to v2 & Verify Binaries (No PyTorch Required)

```powershell
# Convert a legacy v1 .mcncloud.bin to self-describing v2 (byte-exact weight preservation):
python -B Tools\CloudNeural\TrainCloudNeuralShading.py `
    --convert-v1 "$env:SCRATCH\EnvironmentalCloudMlp_2x32.mcncloud.bin" `
    --output Asset\Atmosphere\CloudNeural\EnvironmentalCloudMlp.mcncloud.bin

# Verify any v1 or v2 .mcncloud.bin asset:
python -B Tools\CloudNeural\TrainCloudNeuralShading.py `
    --verify Asset\Atmosphere\CloudNeural\EnvironmentalCloudMlp.mcncloud.bin
```

## Self-Describing Binary Format (`.mcncloud.bin` v2)

All shipped assets under `Asset/Atmosphere/CloudNeural/*.mcncloud.bin` use little-endian `"MCLD"`
v2 with a 64-byte-aligned 128-byte header (`32 B` prefix + `96 B` metadata extension):

1. **`CloudNeuralMlpFileHeader` (`32` bytes, offset `0..31`)**:
   - `uint32 magic = 0x444C434D` (`"MCLD"`)
   - `uint32 version = 2` (`1` remains supported for backward-compatible loading)
   - `uint32 inputDim = 16`
   - `uint32 hiddenDim` (`16`, `32`, `48`, or `64`, multiple of 16 for CoopVec FP16)
   - `uint32 hiddenLayerCount` (`1..6`)
   - `uint32 outputDim = 8`
   - `uint32 layerCount = hiddenLayerCount + 1` (`<= 8`)
   - `uint32 headerExtensionBytes = 96` (`0` for legacy v1)
2. **`CloudNeuralMlpMetadataV2` (`96` bytes, offset `32..127`)**:
   - `uint32 featureSchemaVersion = 1`, `uint32 outputSchemaVersion = 1`,
     `uint32 activationType = 0` (ReLU hidden + Exp3 output), `uint32 flags = 0`
   - `float expShift = 3.0`, `float logitMin = -12.0`, `float logitMax = 8.0`,
     `float whiteFurnaceCap = 1.05`, `float singleScatteringAlbedo = 0.999`
   - `float phaseWeights[3] = (0.45, 0.40, 0.15)` (non-negative, sum `== 1.0 ± 1e-4`)
   - `float phaseG[3] = (0.85, 0.30, -0.30)` (in `[-0.999, 0.999]`)
   - `float reservedOptics = 0.0`
   - `char microphysicsTag[32] = "water_cumulus_mie3"` (null-terminated, zero-padded printable ASCII)
3. **Layer Records (offset `128..EOF`)**:
   - `layerCount` sequential layer records: `[(hiddenDim, 16), (hiddenDim, hiddenDim) * (hiddenLayerCount - 1), (8, hiddenDim)]`.
   - Each record contains a 16-byte `CloudNeuralMlpLayerHeader` (`outDim, inDim, weightCount, biasCount`),
     FP32 row-major weights, and FP32 biases (all finite and representable in IEEE-754 FP16).
   - Exact file size: `128 + layerCount * 16 + totalParams * 4` bytes.

Loaded at runtime by `Source/Runtime/Render/Environment/CloudNeuralResources.cpp` (with per-device
canonical-path caching) into both Portable packed-FP16 and `VK_NV_cooperative_vector`
(`INFERENCING_OPTIMAL_NV` FP16) GPU buffers plus 128-byte `GPUCloudNeuralBindings` descriptor blocks.

## Shipped 3-Tier Pareto Quality Profiles

All three profiles were trained identically on the `768,000`-sample 128-bounce CUDA Monte Carlo
dataset (`60` procedural 3D heterogeneous cloud volumes across all 6 archetypes x `12,800`
stratified queries x `1,024` paths/query, up to 768 bounces; white-furnace `mean(psiSum) = 0.97567`,
`max = 0.9990`; split-half MC noise floor `0.00449` in `log1p(phi_ms)`), for 90 epochs (75 FP32 +
15 QAT-FP16 fine-tuning, AdamW `lr=3e-3 -> 1e-5` cosine, batch size 4096), and evaluated on the same
6 completely unseen 3D cloud volumes (`scenes [54..59]`, `76,800` queries, 1 unseen volume per
archetype).

| Profile | Asset (`Asset/Atmosphere/CloudNeural/`) | Topology | Params | FP16 Size | v2 File Bytes | CoopVec MatMuls | MACs / Eval | Unseen HDR PSNR (CoopVec FP16) | `Phi_MS` PSNR | `Psi` PSNR | FP16 Δ vs FP32 | White-Furnace `max` (`>1.05`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Performance`** | `EnvironmentalCloudMlp_Perf.mcncloud.bin` | `2x16` (`16->16->16->8`) | `680` | `1.33 KiB` | `2,896 B` | `3` | `640` | `41.08 dB` | `26.73 dB` | `30.54 dB` | `+0.0037 dB` | `1.0601` (`0.0039%`) |
| **`Balanced`** *(Default)* | `EnvironmentalCloudMlp.mcncloud.bin` | `2x32` (`16->32->32->8`) | `1,864` | `3.64 KiB` | `7,632 B` | `3` | `1,792` | `41.75 dB` | `27.71 dB` | `30.89 dB` | `-0.0019 dB` | `1.0442` (`0.0000%`) |
| **`Quality`** | `EnvironmentalCloudMlp_Quality.mcncloud.bin` | `4x64` (`16->64->64->64->64->8`) | `14,088` | `27.52 KiB` | `56,560 B` | `5` | `13,824` | `43.01 dB` | `29.39 dB` | `32.48 dB` | `+0.0022 dB` | `1.0207` (`0.0000%`) |

### Per-Archetype Unseen HDR PSNR (CoopVec FP16)

| Profile | Cumulus | CB / Anvil | Stratocumulus | Wispy | Overcast | 3D Voxel Hero | `max\|W\|` / `max\|b\|` | `maxHiddenAct` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Performance` (`2x16`)** | `46.85 dB` | `40.40 dB` | `42.98 dB` | `46.96 dB` | `40.72 dB` | `36.19 dB` | `2.507` / `10.000` | `6.66` |
| **`Balanced` (`2x32`)** | `49.10 dB` | `40.98 dB` | `44.69 dB` | `48.64 dB` | `42.02 dB` | `36.31 dB` | `2.801` / `10.000` | `5.09` |
| **`Quality` (`4x64`)** | `49.89 dB` | `41.87 dB` | `46.52 dB` | `50.73 dB` | `44.32 dB` | `37.38 dB` | `5.137` / `10.000` | `8.34` |
