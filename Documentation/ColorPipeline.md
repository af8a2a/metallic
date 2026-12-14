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

## Validation

- **Pure-CPU tests (`MetallicSceneTests`, zero `GTEST_SKIP()` under both `METALLIC_HAS_OPENEXR_CORE=1` and `0`)**:
  - `OpenEXRColor.ChromaticitiesAndBradfordConversion`: SMPTE RP 177 + Bradford matrices vs `ColorSpaceMatrices.h`, Display-P3 and imaginary ACES AP0 primaries, neutral `0.18` preservation, precedence rules, and degenerate/malformed rejections.
  - `OpenEXRColor.DecodePixelExactChromaticitiesAndBoundaryErrors`: synthetic uncompressed `FLOAT` RGBA, `HALF` RGB, and single-channel `Y` EXRs, metadata attributes, and boundary rejections (or explicit unavailable-build diagnostic when `METALLIC_HAS_OPENEXR_CORE=0`).
  - `OpenEXRColor.SceneLoaderMaterialTexturesAndRepoAssets`: async `SceneLoader` glTF + EXR `RGBA32Sfloat` mip-chain decode, corrupted EXR warning propagation, and decoding shipped repo EXRs (`Asset/Terrain/TerrainRockWeight.exr` ZIP FLOAT R and `Asset/LookDev/WhiteStudio02/white_studio_02_colorchart_ref.exr` PIZ HALF RGB).
- **GPU tests (`MetallicRHITestsCore`, `--rhi-bindless --rhi-validation`)**:
  - `ColorSpace.*` and `RHIRendering.working_color_cpu_gpu_texture_contract`.
  - `RHIRendering.openexr_material_texture_upload_and_color_flags`: uploads Display-P3 `baseColorTexture`, ACEScg `emissiveTexture`, and Data `metallicRoughnessTexture` through both `Scene::load` (`CPUMaterialTexturePrefetch`) and `SceneLoader` (`decodedMips`), validating `Format::RGBA32Sfloat`, `transform0.w` bit flags, and GPU `TextureResourceProbe.slang` readbacks.
- **Static audit**: `cmake -DSOURCE_DIRECTORY=. -P Tools/CheckWorkingColor.cmake` (`MetallicWorkingColorAudit`).

## Remaining External Boundaries (Tracked in Issue #54 Slice 2)

The following items remain outside Slice 1 and require optional SDK builds (`METALLIC_ENABLE_NRD=ON`, `METALLIC_ENABLE_OPENUSD=ON`):

1. **Native wide-gamut AP1 denoising (`METALLIC_ENABLE_NRD=ON`)**: NRD RELAX/SIGMA frontend signals currently convert working RGB -> linear Rec.709 before packing (which can clip negative Rec.709 components of out-of-Rec.709 AP1 colors). Native AP1 denoiser evaluation and GPU validation require an `NRD=ON` build.
2. **Full USD / MaterialX color-management matrix (`METALLIC_ENABLE_OPENUSD=ON`)**: Complete USD/MaterialX color-space node graph lowering and multi-format UsdUVTexture validation require an `OPENUSD=ON` build.
3. **Full OpenColorIO (OCIO) config/LUT runtime**: Slice 1 parses standard `ocio:colorSpace` header names and CIE `chromaticities`, not arbitrary OCIO `.ocio` config files or custom 3D LUT view/display chains.
