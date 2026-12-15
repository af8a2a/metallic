# Metallic Color Pipeline & OpenEXR Ingestion

Metallic renders in scene-linear **ACEScg (AP1 / ACES white, approximately D60)** by default, with `METALLIC_WORKING_COLOR_SPACE=rec709` available as a process-lifetime compatibility mode.

## Working Space & Matrix Source

- `METALLIC_WORKING_COLOR_SPACE=acescg` (default) selects ACEScg (AP1 / ACES D60); `rec709` selects linear Rec.709 / D65.
- `Source/Runtime/Render/Core/ColorSpaceMatrices.h` is the shared CPU/Slang matrix source for Rec.709, AP0, AP1, Rec.2020, and Bradford D65 <-> D60 chromatic adaptation.
- `Source/Runtime/Render/Core/ColorSpace.h` and `Shaders/Interop/MaterialTextureDecode.slang` share the `TextureInfo.transform0.w` numeric bit mask:

| Bits | Meaning |
| --- | --- |
| `0` (`1u`) | Sample is already linear (explicit linear tag, KTX2 hardware decode, or `Format::RGBA32Sfloat` OpenEXR) |
| `1` (`2u`) | BC5 normal XY reconstruction |
| `2` (`4u`) | Data usage (no transfer or gamut conversion) |
| `3..4` (`(flags >> 3) & 3`) | Source primaries: `0 = Rec.709`, `1 = ACES AP1 (ACEScg)`, `2 = ACES AP0`, `3 = Rec.2020` |

## OpenEXR Ingestion & Chromaticities Conversion (Issue #54 Slice 1)

### Decoder & Boundary Validation

- `Source/Runtime/Render/Environment/OpenEXRDecode.h` and `OpenEXRDecode.c` are compiled into `MetallicRuntimeScene` (shared by scene loading, material texture upload, and environment lighting).
- When `External/OpenUSD/pxr/imaging/plugin/hioOpenEXR/OpenEXR/OpenEXRCoreUnity.h` is present (`METALLIC_HAS_OPENEXR_CORE=1`), OpenEXRCore decodes scanline and tiled EXR images across standard compressions (`NONE`, `RLE`, `ZIPS`, `ZIP`, `PIZ`, `PXR24`, `B44`, `B44A`, `DWAA`, `DWAB`) and `HALF`/`FLOAT` channels (`R/G/B/A` or luma `Y`) into tightly packed linear `RGBA32Sfloat` pixels.
- When OpenEXRCore is absent (`METALLIC_HAS_OPENEXR_CORE=0`, e.g. hosted CPU CI with `submodules: false`), `metallicDecodeOpenEXRMemoryWithMetadata` fails explicitly with a clear diagnostic rather than crashing or silently substituting fallback pixels.
- Header attributes are parsed and validated at the decode boundary:
  - `chromaticities`: validated using **SMPTE RP 177-1993** directly in XYZ (without dividing by primary `y`, supporting imaginary ACES AP0 primaries where `blueY = -0.0770` and `greenY = 1.0`). Non-finite coordinates, out-of-range values (`|v| > 2.0`), white points outside the positive CIE XYZ octant, collinear primaries (`|det| <= 1e-7`), and non-positive primary luminance weights (`Sr, Sg, Sb <= 1e-6`) are rejected explicitly.
  - `whiteLuminance`: must be finite and strictly positive (`> 0`).
  - `acesImageContainerFlag` (`int`): captured when present; wrong attribute types are rejected explicitly.
  - Header color-space strings: `ocio:colorSpace`, `colorSpace`, and `colorspace`.

### Precedence & Bradford Primaries Conversion

`Source/Runtime/Render/Core/OpenEXRColor.h` resolves source chromaticities with strict precedence:

1. **Explicit linear caller/material override** (non-linear overrides such as `srgb` are rejected for linear OpenEXR inputs).
2. **EXR `chromaticities` header attribute** (arbitrary valid CIE 1931 xy primaries + white point).
3. **EXR header color-space string** (`ocio:colorSpace` / `colorSpace` / `colorspace`, recognizing ACEScg/AP1, ACES2065-1/AP0, Rec.709/linear-sRGB, Rec.2020, and Display-P3 aliases; unknown names without `chromaticities` fail explicitly).
4. **SMPTE ST 2065-4 `acesImageContainerFlag == 1`** -> ACES AP0 (`D60`).
5. **OpenEXR default** -> linear Rec.709 (`D65`).

`computeChromaticitiesToWorkingMatrix` computes `XYZToWorking * Bradford(srcWhite -> targetWhite) * RGBToXYZ(src)` in `double` precision, returning exact `kIdentityMatrix` when source chromaticities already match the active working space within `1e-5`.

### Environment Maps & Material / Scene Textures

- **Environment maps (`Source/Runtime/Render/Subsystem/EnvironmentLightingSubsystem.cpp`)**:
  - EXR environments decode via `metallicDecodeOpenEXRMemoryWithMetadata` and transform via `resolveEXRToWorkingMatrix` into the active working space **before** spherical mip generation, SH projection, specular convolution, and importance PDF construction.
  - Existing RGBE `.hdr` and LDR environment decoding paths are preserved unchanged.
- **Material & scene textures (`scene.h`, `SceneLoader.cpp`, `ScenePathTraceResources.cpp`, `VisibilityBufferPass.cpp`)**:
  - `.exr` URIs and embedded OpenEXR `bufferView`s decode into `RenderImage::PixelFormat::RGBA32Sfloat` with float32 box-filtered mip chains (`16 B/px`, 16-byte aligned upload offsets) and retained `RenderImage::EXRDecodeMetadata`.
  - Both `ScenePathTraceResources` (`stampTextureFormat`, `buildTextureFormatFlags`) and `VisibilityBufferPass` (`materialTextureRemap` linear bit) mark `Format::RGBA32Sfloat` as linear (`bit 0 = 1u`), preventing erroneous shader-side sRGB decoding.
  - For **Color-semantic** EXR textures without an explicit linear material override:
    - Standard primaries matching the 4-entry GPU enum (`Rec.709`, `ACESAP1`, `ACESAP0`, `Rec.2020`) stamp `bits 3..4` directly with zero CPU pixel mutation.
    - Arbitrary custom primaries outside the 4-entry GPU enum (e.g. **Display-P3**) convert linear RGB to the active working color space on CPU (preserving alpha) and stamp the working-space primaries. If the same image is shared across incompatible Data or explicit-override slots, raw float channels are preserved with an explicit warning.
  - **Data-semantic** EXR textures (roughness, normals, displacement, terrain weight maps) bypass gamut conversion and upload raw `RGBA32Sfloat` values unchanged.
  - 8-bit `channelComposition` explicitly rejects float32 EXR sources rather than silently reinterpreting float bytes as `uint8_t`.

## Native Wide-Gamut NRD Denoising (Issue #54 Slice 2A)

### Explicit Transport Mode & Shader Cache Isolation

- `METALLIC_NRD_COLOR_SPACE=working` (default) keeps non-negative scene-linear working-space radiance (ACEScg / AP1 under `METALLIC_WORKING_COLOR_SPACE=acescg`, linear Rec.709 under `rec709`) through NRD RELAX and REBLUR without converting to Rec.709 at the frontend.
- `METALLIC_NRD_COLOR_SPACE=rec709` selects the explicit Rec.709 adapter for vendor comparison/compatibility (`parseNRDColorSpaceMode` / `nrdColorSpaceMode` in `Source/Runtime/Render/Core/ColorSpace.h`). Invalid values throw `std::invalid_argument`.
- `SlangSessionDesc.inc` injects `METALLIC_NRD_COLOR_SPACE_WORKING=1|0` process-wide; `SlangRequestPolicy.inc` rejects per-shader overrides; `SlangCompiler.cpp` hashes `nrdColorSpaceMode()` into both SPIR-V request keys and module-IR cache keys.
- `Shaders/Interop/NRDEncoding.slang` owns the paired explicit helpers (`encodeNrdRadianceWorking` / `decodeNrdRadianceWorking` / `packNrdRadianceHitDistanceWorking` and `encodeNrdRadianceRec709` / `decodeNrdRadianceRec709` / `packNrdRadianceHitDistanceRec709`), plus active process-wide `encodeNrdRadiance` / `decodeNrdRadiance` / `packNrdRadianceHitDistance`. `SceneRTXDI.slang`, `RTXDIConfidence.slang`, and `RTXDIComposite.slang` all share `NRDEncoding` so encode/confidence/decode cannot drift.

### Vendor Constraints & Internal Luminance Weights

- **Pool precision & non-negativity**: All RELAX and REBLUR radiance/history pools (`Source/Runtime/Render/Denoising/NRDRelax.cpp`, `NRDReblur.cpp`) use `Format::RGBA16_SFLOAT`. Physically valid AP1 radiance is non-negative (`R, G, B >= 0`), so RELAX frontend sanitization (`clamp(radiance, 0, NRD_FP16_MAX)`), RELAX YCoCg history-box clamping, and REBLUR YCoCg encoding/decoding preserve out-of-Rec.709 AP1 colors without gamut clipping. By contrast, `METALLIC_NRD_COLOR_SPACE=rec709` converts AP1 colors outside Rec.709 to negative Rec.709 coordinates that `RELAX_FrontEnd_PackRadianceAndHitDist(..., sanitize=true)` clamps to `0`, introducing measurable chromaticity shift and spurious energy gain.
- **Luminance edge-stopping & moments**: Upstream NRD / `External/MathLib/ml.hlsli` hardcode Rec.709 luminance weights `(0.2126, 0.7152, 0.0722)`, which under-weight AP1 red by ~22% and over-weight AP1 blue by ~34%. Leaving the third-party `External/MathLib` submodule unmodified, Metallic's vendored Slang port (`Shaders/Interop/Denoising/NRD/`) routes illumination and material luminance calls in RELAX (`RELAX_TemporalAccumulation`, `RELAX_HistoryClamping`, `RELAX_AntiFirefly`, `RELAX_Atrous`, `RELAX_AtrousSmem`) and REBLUR (`REBLUR_TemporalStabilization`) through `_NRD_Luminance`, which uses AP1 `kAP1ToXYZ[1] = (0.2722287168, 0.6740817658, 0.0536895174)` when `METALLIC_WORKING_SPACE_ACESCG && METALLIC_NRD_COLOR_SPACE_WORKING`, and Rec.709 weights otherwise.
- **Non-radiance / debug paths**: SIGMA shadow penumbra/translucency and validation heatmap overlays retain their original vendor thresholds; any negative AP1 values (outside the AP1 gamut) remain subject to NRD's non-negative sanitization contract.

## Validation

- **Pure-CPU tests (`MetallicSceneTests`, zero `GTEST_SKIP()` under both `METALLIC_HAS_OPENEXR_CORE=1` and `0`)**:
  - `OpenEXRColor.ChromaticitiesAndBradfordConversion`: SMPTE RP 177 + Bradford matrices vs `ColorSpaceMatrices.h`, Display-P3 and imaginary ACES AP0 primaries, neutral `0.18` preservation, precedence rules, and degenerate/malformed rejections.
  - `OpenEXRColor.DecodePixelExactChromaticitiesAndBoundaryErrors`: synthetic uncompressed `FLOAT` RGBA, `HALF` RGB, and single-channel `Y` EXRs, metadata attributes, and boundary rejections (or explicit unavailable-build diagnostic when `METALLIC_HAS_OPENEXR_CORE=0`).
  - `OpenEXRColor.SceneLoaderMaterialTexturesAndRepoAssets`: async `SceneLoader` glTF + EXR `RGBA32Sfloat` mip-chain decode, corrupted EXR warning propagation, and decoding shipped repo EXRs (`Asset/Terrain/TerrainRockWeight.exr` ZIP FLOAT R and `Asset/LookDev/WhiteStudio02/white_studio_02_colorchart_ref.exr` PIZ HALF RGB).
- **GPU tests (`MetallicRHITestsCore` / `MetallicRHITestsRenderGraph`, `--rhi-bindless --rhi-validation`)**:
  - `ColorSpace.*` (including `parseNRDColorSpaceMode` / `nrdUsesAP1WorkingColor` matrix) and `RHIRendering.working_color_cpu_gpu_texture_contract` (including per-shader `METALLIC_NRD_COLOR_SPACE_WORKING` override rejection and explicit working-space vs Rec.709 adapter probe rows).
  - `RHIRendering.openexr_material_texture_upload_and_color_flags`: uploads Display-P3 `baseColorTexture`, ACEScg `emissiveTexture`, and Data `metallicRoughnessTexture` through both `Scene::load` (`CPUMaterialTexturePrefetch`) and `SceneLoader` (`decodedMips`), validating `Format::RGBA32Sfloat`, `transform0.w` bit flags, and GPU `TextureResourceProbe.slang` readbacks.
  - `RHIRendering.rtxdi_typed_post_process_pixels_history` and `RHIRendering.rtxdi_confidence_pre_exposure_domain`.
- **Native NRD GPU tests (`MetallicNRDTests`, `METALLIC_ENABLE_NRD=ON`)**:
  - `NRDGPU.WideGamutAP1RadiancePreserved`: verifies RELAX and REBLUR YCoCg preserve all three out-of-Rec.709 AP1 primaries without gamut clipping.
  - `NRDWorkingColor.WideGamutMaterialAndLightingNoClipping` across three CTest environments (`MetallicNRDTests` default `acescg+working`, `MetallicNRDWorkingColorRec709Adapter` `acescg+rec709`, and `MetallicNRDWorkingColorRec709` `rec709`): compares NRD-off (`RTXDI.color`) vs NRD-on (`Composite.color`) under an out-of-Rec.709 AP1 EXR environment (`{0.04, 4.0, 0.04}` AP1) + AP1 EXR material (`{0.18, 0.90, 0.18}` AP1) + neutral control surface (`{0.8, 0.8, 0.8}`). Measured on RTX 5060 (Driver 621.01, 16 frames @ 64x64):

| Working Space / NRD Mode | `RTXDI` Rec.709 R/Total | `Composite` Rec.709 R/Total | Neutral `Composite` Rec.709 R/Total | Full Chroma Delta | Neutral Chroma Delta | Material Chroma Delta | Full Energy Rel. Delta | Clipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `acescg` / `working` (default) | `-0.6042` | `-0.6041` | `-0.5936` | `3.43e-5` | `3.58e-5` | `2.05e-5` | `1.41%` | No |
| `acescg` / `rec709` (adapter) | `-0.6042` | `-0.1797` | `+4.70e-7` | `0.2215` | `0.3093` | `0.1156` | `32.78%` | Yes |
| `rec709` / `working` (control) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.23%` | No (clamped at scene input) |
- **Static audits**: `cmake -DSOURCE_DIRECTORY=. -P Tools/CheckWorkingColor.cmake` (`MetallicWorkingColorAudit`) and `Tools/CheckRepositoryConventions.py`.

## Remaining External Boundaries (Tracked in Issue #54 Slice 2B)

The following items remain outside Slices 1 and 2A:

1. **Full USD / MaterialX color-management matrix (`METALLIC_ENABLE_OPENUSD=ON`)**: Complete USD/MaterialX color-space node graph lowering, supported/unsupported diagnostic matrix, and multi-format UsdUVTexture validation require an `OPENUSD=ON` build.
2. **Full OpenColorIO (OCIO) config/LUT runtime**: Slices 1 and 2A parse standard `ocio:colorSpace` header names and CIE `chromaticities`, not arbitrary OCIO `.ocio` config files or custom 3D LUT view/display chains.
