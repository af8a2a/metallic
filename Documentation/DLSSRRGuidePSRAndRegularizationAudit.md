# DLSS-RR Guide Extraction, Primary Surface Replacement (PSR), Path Regularization, and Sky Guide Audit (Issue #43)

## Status

- **Scope**: Slice 1 codebase-cited audit, multi-scene source-asset mirror audit, standalone AC5 technical decisions (path regularization and sky albedo / zero sky normal guides), and exact Slice 2 `METALLIC_ENABLE_STREAMLINE=ON` measurement/A-B specification (`Refs #43.`).
- **Build-gate boundary**: `CMakePresets.json:76` sets `"METALLIC_ENABLE_STREAMLINE": false` in `metallic-ci` (`build-ci`), and `tests/CMakeLists.txt:217-228` gates `MetallicEditorDLSSCameraSmoke` behind `if(METALLIC_ENABLE_STREAMLINE)`. Live Streamline DLSS-RR evaluation and Slice 2 PSR A/B require a `METALLIC_ENABLE_STREAMLINE=ON` preset (`metallic-dev` at `CMakePresets.json:34` or `metallic-full` at `CMakePresets.json:65`) on a DLSS-RR-capable NVIDIA GPU.
- **No unmeasured PSR benefit claims**: Per Issue #43 AC1, source-texture statistics are **not** GPU screen-space mirror coverage; this document records exact source-material bounds and explicitly defers any PSR visual/performance benefit claim until Slice 2 GPU screen-space coverage and `STREAMLINE=ON` A/B captures run.
- **Historical context**: Earlier notes (`Documentation/PsrAssessment.md`, `Documentation/DlssRayReconstruction.md`, `Documentation/NRDColorContract.md`) were pruned in commit `cd88676e` before `OpenPBRGuidesCore`, `splitPrimaryGuides`, `wavefrontPathTrace`, and `OpenPBRRadianceCache` (SHaRC) matured. Every architectural citation below is verified directly against live `modernization` source.

---

## 1. Live DLSS-RR Guide Contract and Codebase Audit

### 1.1 Streamline DLSS-RR Interface and Tag Contract

| Contract Item | Live Implementation | Reference (`file:line`) |
| --- | --- | --- |
| Path-trace color output | Scene-linear ACEScg HDR `Format::RGBA32Sfloat` (`DisplayColorEncoding::SceneLinear`); preserves solar disks (`~1e9 cd/m²`) prior to downstream `AutoExposure` + `ColorGrading (aces2)` | `Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:156-162`, `Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json:44-52` |
| Exported guide textures (`exportDenoiserGuides=true`) | 7 textures: `albedo` (`RGBA16Sfloat`), `specularAlbedo` (`RGBA16Sfloat`), `normalRoughness` (`RGBA16Sfloat`), `motionVectors` (`RG16Sfloat`), `linearDepth` (`R32Sfloat`), `specularHitDistance` (`R32Sfloat`), `depth` (`R32Sfloat`) | `Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:209-231` |
| Streamline DLSS-RR tagged buffers | 8 tags: `ScalingInputColor`, `ScalingOutputColor`, `Albedo`, `SpecularAlbedo`, `NormalRoughness`, `MotionVectors`, `LinearDepth`, `SpecularHitDistance` | `Source/Runtime/Render/RenderPass/BuiltinPass/StreamlineDLSSRRPass.cpp:95-124`, `Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp:1897-1906` |
| Specular motion vectors | **Not wired**: no `specularMotionVectors` field in `StreamlineDLSSRRDesc` and no `sl::kBufferTypeSpecularMotionVectors` tag | `Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.h:146-162`, `VulkanStreamline.cpp:1897-1906` |
| DLSS-RR SDK options & preset | `colorBuffersHDR = eTrue`, `normalRoughnessMode = ePacked`, `preExposure = 1.0f`, `exposureScale = 1.0f`, `DLSSDPreset::ePresetF` across all enabled modes | `Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp:813-849` |
| Temporal motion & jitter contract | `mvecScale = {1, 1}`, `depthInverted = eFalse`, `cameraMotionIncluded = eTrue`, `motionVectors3D = eFalse`, `motionVectorsDilated = eFalse`, `motionVectorsJittered = eFalse`; shader subtracts jittered sample position (`currentPixelCenter + view.jitter.xy`) and projects sky at infinity (`w = 0`, `view.previous.eye + direction * zFar`) | `Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp:750-770`, `Shaders/Modules/ScenePathMath.slang:174-203` |

### 1.2 OpenPBR & Standard Guide Extraction Paths (All Single-Primary-Hit)

All five live guide-export execution paths evaluate guides strictly at the **first primary ray hit** (zero mirror reflection prefix sharing):

1. **Fused OpenPBR Compute (`samples >= 1`, default)**: `Shaders/Modules/OpenPBRPathTracing/OpenPBRPathTrace.slang:165-184` traces `traceClosest(ray, push, hit)` at `depth == 0, alphaLayers == 0`, caches `primaryQuery` on sample `0`, and immediately calls `evaluateAndWriteOpenPbrPrimaryGuides` (`Shaders/Modules/OpenPBRGuidesCore.slang:75-85`) **before** `shadeOpenPBRPathVertex` (`OpenPBRPathTrace.slang:202`).
   - Guide evaluation runs with an **independent `guideSeed`** (`0x85ebca6bu`, `OpenPBRGuidesCore.slang:80-81`) and `faceForwardNormal = true, debugNormalOverrides = false` (`Shaders/Modules/OpenPBRSurface.slang:1259`), decoupled from path shading (`faceForwardNormal = false, debugNormalOverrides = true` at `Shaders/Modules/OpenPBRPathTracing/OpenPBRPathVertex.slang:141`).
   - Stochastic `ALPHA_BLEND` skip occurs *after* primary guides are written (`OpenPBRPathVertex.slang:518-528`), so guides always reflect the first geometric hit.
2. **Single-Sample Fused OpenPBR (`METALLIC_PT_SINGLE_SAMPLE && !METALLIC_PT_SPLIT_PRIMARY`)**: `Shaders/Modules/OpenPBRPathTracing/OpenPBRGuides.slang:44-66` -> `OpenPBRPathContinuation.slang:20-28` -> `queryOpenPbrPrimaryStage` (`OpenPBRGuidesCore.slang:88-94`).
3. **Split Primary Guides (`splitPrimaryGuides=true`, default `false` at `ScenePathTracePass.cpp:53`)**: `Shaders/Features/PathTracing/OpenPBRPrimaryGuides.slang:22-41` -> `queryOpenPbrPrimaryStageCompacted` (`OpenPBRGuidesCore.slang:99-113`) writes primary guides, resolves sky misses immediately (writing `environmentRadiance` and `specularHitDistance = 0.0`), and compacts active surface hits into 32-byte `StreamRawHit` records for Pass 2 (`OpenPBRPathContinuation.slang:33-57`).
4. **Wavefront OpenPBR (`wavefrontPathTrace=true`, default `false` at `ScenePathTracePass.cpp:54`)**: `Shaders/Features/PathTracing/OpenPBRWavefrontPrimary.slang:24-62` writes primary guides at line `44` and partitions primary hits into Opaque/Complex queues.
5. **Standard BSDF Guides (`bsdf != openpbr`)**: `Shaders/Features/PathTracing/ScenePathTraceGuides.slang:60-74` -> `Shaders/Modules/SceneStandardGuides.slang:23-107`.
   - Note roughness-floor discrepancy: Standard guides clamp roughness to `[0.02, 1.0]` (`SceneStandardGuides.slang:70`), whereas OpenPBR guides clamp to `[0.001, 1.0]` (`OpenPBRGuidesCore.slang:45`).

### 1.3 OpenPBR Microfacet Floor, Specular Hit Distance, and Sky-Guide Implementation Traps

Three codebase-specific findings directly constrain any future PSR or sky-guide work:

1. **`DeltaSpecularSupported = false` in OpenPBR (`Shaders/Modules/OpenPBR/BSDF.slang:442-445`)**:
   - `const bool DeltaSpecularSupported = false;`, `const float MinMicrofacetRoughness = 0.001f;`, `const float MinMicrofacetAlpha = openPBRSquare(MinMicrofacetRoughness);` (`1e-6`).
   - Consequently, even `roughness == 0` metallic mirrors evaluate as narrow GGX glossy lobes (`kBSDFGlossy`), **not** Dirac delta lobes (`kBSDFDelta` from `OpenPBRClosure.slang:82`). A Slice 2 PSR gate must inspect resolved opaque metallic inputs (`base_metalness`, `specular_roughness`, `transmission_weight`, `coat_weight`, `opacity`), **not** `kBSDFDelta`.
2. **Specular hit distance (`OpenPBRPathVertex.slang:317-321, 465-480`)**:
   - Currently captures `captureSpecularHitDistance` only at `depth == 0` when `scatter.flags` contains `kBSDFReflection` and `(kBSDFGlossy | kBSDFDelta)`, writing `hit.t` on the bounce-1 surface hit or `65504.0` on a sky miss (only sample `0` writes `firstSampleSpecularHitDistance` when `samples > 1`, `OpenPBRPathTrace.slang:365-367`).
   - Under PSR, `specularHitDistance` must be measured from the **replaced virtual surface** (not the skipped mirror plane) to keep virtual depth, virtual normal, and specular hit distance mutually consistent.
3. **Hidden `safeNormalize` override on sky normals (`Shaders/Modules/SceneGuideOutput.slang:23-34, 44-45, 63-64`)**:
   - `makeDefaultDlssRrGuideData` sets `albedo = (0,0,0)`, `specularAlbedo = (0,0,0)`, `normal = (0,1,0)`, `roughness = 1.0`, `linearDepth = zFar`, `specularHitDistance = 0.0`.
   - Crucially, **both** `writeDlssRrPrimaryGuides` (line `45`) and `writeDlssRrGuides` (line `64`) execute `Metallic::safeNormalize(data.normal, float3(0.0, 1.0, 0.0))`. Setting `data.normal = float3(0,0,0)` alone would be **silently overwritten back to `(0,1,0)`** unless miss pixels bypass `safeNormalize`!

---

## 2. Shipped Asset Mirror Audit vs. Screen-Space Coverage Gap (AC1)

Reproducible audit via `Tools/Perf/CheckDLSSRRGuideAudit.py` (reads source ORM textures without sRGB conversion, applying glTF `metallicFactor` / `roughnessFactor`, matching shader decoding):

- **Reference cutoff (`vk_denoise_dlssrr` @ `f8113a84`)**: `metallic == 1.0` and `roughness² <= 0.0014142² + 0.001` (`roughness <= 0.031654`).
- **Relaxed cutoff**: `metallic >= 0.98` and `roughness <= 0.05`.

| Shipped Asset | Materials Audited | Ref-Gate Texels (`m==1, r<=0.03165`) | Relaxed-Gate Texels (`m>=0.98, r<=0.05`) | Notable Material Breakdown |
| --- | --- | --- | --- | --- |
| `Asset/ABeautifulGame/glTF/ABeautifulGame.gltf` (shipped DLSS-RR sample) | `15` | **`0`** across all 15 | `10` (`5` = `0.000119%` each in `Bishop_Black`, `Bishop_White`) | `Chessboard`: `r = 0.0549 / 0.2706 / 0.4784`, `m_max = 0.9647`; `Pawn_Top_White/Black`: glass (`transmissionFactor = 1.0`, outside opaque metallic PSR) |
| `Asset/Sponza/glTF/Sponza.gltf` | `25` | `1,898` (`mat_13`: `919` = `0.088%`; `mat_21`: `979` = `0.093%`) | `216,169` (`mat_13`: `20.22%`; `mat_21`: `0.39%`) | Small bronze/metal trims have localized smooth metal texels; rest of scene is matte/rough masonry & fabric |
| `Asset/Characters/Gemini/Materials/*.material` (17 ORM-textured materials) | `17` | **`0`** | **`0`** | `Gilt.material`: `r = 0.1412 / 0.2118 / 0.2980`, `m_max = 0.9608` |
| `Asset/StandfordBunny/scene.gltf` | `1` | **`0`** | **`0`** | Constant `metallicFactor = 0.0, roughnessFactor = 0.9` |
| `Asset/meet_mat.glb` | `1` | **`0`** | **`0`** | Constant `metallicFactor = 0.0, roughnessFactor = 0.6` |

### Why Source-Texel Audits Cannot Substitute for AC1 Screen-Space Coverage

Source-texture counts include unmapped UV texels and omit camera framing, perspective foreshortening, ray-cone mip filtering, runtime BC compression, OpenPBR coat-over-base roughness widening (`BSDF.slang:434-439`), and runtime material overrides. Therefore:

- On `ABeautifulGame`, source texels strongly predict near-zero activation (`0` texels at the reference cutoff), justifying keeping PSR **deferred** for the chess scene rather than porting blindly.
- On `Sponza` (`mat_13`/`mat_21`) and any future mirror-bearing scene, actual screen-pixel activation **must** be measured on the GPU in screen space (Slice 2 Step A below) before claiming any PSR visual or temporal-stability benefit.

---

## 3. Standalone Technical Decisions (AC5)

Per Issue #43, **path regularization** and **sky albedo / sky normal guides** are decided independently of PSR.

### 3.1 Decision: Path Regularization — **DO NOT ADOPT (Reject for Default Path; Defer Opt-In Only)**

**Decision**: Do **not** implement monotonic path roughness regularization on Metallic's default OpenPBR or Standard path-tracing paths.

**Evidence & Technical Rationale**:
1. **Breaks unbiased reference oracle & equivalence contract**: Metallic's path tracer serves as the unbiased physical reference for OpenPBR material validation (`Documentation/MaterialSystemM8RayExecution.md`, `CompareRenderFrames.py` `2e-5 + 2e-5 * |ref|` HDR policy). Propagating `maxRoughness` along bounces introduces non-vanishing bias (dulling indirect reflections inside metallic cavities and glass-over-metal interactions like `ABeautifulGame`'s transmissive pawns over metallic pieces) and breaks energy alignment with OpenPBR's precomputed multi-scattering LUTs (`OpenPBRSurface.slang:54-71`).
2. **SHaRC already addresses real-time indirect variance in DLSS-RR**: Metallic's shipped DLSS-RR OpenPBR graph (`Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json:88-90`) already enables `cacheMode: "sharc"`, `sharc.queryMinDepth: 1`, `sharc.updateMaxDepth: 12`. In `Shaders/Modules/OpenPBRPathTracing/OpenPBRRadianceCache.slang:281-350`, `openPbrCacheAddress` and `openPbrCacheCanQuery` already terminate diffuse and rough-specular (`specular_roughness >= max(sharcMinRoughness, 0.2)`, line `297`) indirect suffixes at `depth >= 1` via hashed world-space radiance reuse whenever `hit.t > voxelSize * sqrt(3)` and `cone.width > voxelSize` (line `348`). This suppresses diffuse-to-glossy indirect variance without biasing `cacheMode: "off"` reference renders or primary smooth reflections. (Note: `ScenePathTrace.slang:96, 256, 402` tracks `cache.materialRoughnessPrev` solely for Standard-path SHaRC query gating, not BSDF roughening.)
3. **Zero evidenced residual firefly deficit**: No `STREAMLINE=ON` capture with `cacheMode: "sharc"` + `DLSSDPreset::ePresetF` currently shows unresolved secondary-specular fireflies requiring biased BSDF roughening.

**Explicit Reopen Gate**: Reopen only if a `STREAMLINE=ON` DLSS-RR capture with `cacheMode = "sharc"` demonstrates persistent secondary-specular fireflies (`> 3%` temporal RMSE or visible firefly spikes after 16-frame RR convergence) that SHaRC tuning and MIS cannot eliminate. If reopened, implement strictly as an opt-in `pathRegularization` toggle (default `false`), automatically disabled whenever `accumulate = true` or `cacheMode = "off"`, and applied only at `depth >= 1` after a non-specular scatter.

---

### 3.2 Decision: Sky Albedo Guide & Zero Sky Normal — **DEFER Sky Albedo (Do Not Copy Naive Tone-Mapped Albedo); CANDIDATE Zero Sky Normal for Slice 2 `STREAMLINE=ON` A/B**

#### A. Tone-Mapped Sky Diffuse Albedo Guide (`albedo` on `!primaryFound`) — **DO NOT ADOPT AS-IS (Defer)**

**Decision**: Keep `data.albedo = float3(0, 0, 0)` on sky misses by default (`SceneGuideOutput.slang:26`); do **not** port `vk_denoise_dlssrr`'s fixed tone-mapped environment color into `guideAlbedo` without a dedicated HDR/ACEScg design and `STREAMLINE=ON` A/B.

**Evidence & Technical Rationale**:
1. **Scene-linear ACEScg HDR + downstream `AutoExposure` mismatch**: Metallic outputs unexposed scene-linear ACEScg HDR (`Format::RGBA32Sfloat`) to `DLSSRR` with `preExposure = 1.0f, exposureScale = 1.0f` (`VulkanStreamline.cpp:823-824`), running `AutoExposure` and `ColorGrading (aces2)` **after** `DLSSRR` (`pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json:44-52`). In `PhysicalAtmosphere` mode (`EnvironmentSampling.slang:366-369`), solar disks reach `~1e9 cd/m²` (`ScenePathTracePassSetup.cpp:160`). Writing a fixed-exposure Reinhard-mapped environment color into `saturate()`-clamped `RGBA16Sfloat` `guideAlbedo` (`SceneGuideOutput.slang:42`) causes exposure-dependent albedo shifts, ACEScg-to-`[0,1]` saturation clipping, and foreground-silhouette halo risk where bright sky meets dark geometry.
2. **Duplicate sky/cloud evaluation cost in fused path**: In `OpenPBRPathTrace.slang:178-181`, `evaluateAndWriteOpenPbrPrimaryGuides` executes **before** `openPbrComputeMissRadiance` (`OpenPBRPathVertex.slang:469`). Evaluating `environmentRadiance` inside `evaluateOpenPbrDlssRrGuides` would double-evaluate HDRI/physical atmosphere/volumetric clouds on sky pixels unless fused miss resolution is refactored to pass the miss radiance into guide export (unlike `queryOpenPbrPrimaryStageCompacted` at `OpenPBRGuidesCore.slang:105-111`, which resolves misses in the same function).

**Explicit Reopen Gate**: Reopen only if a `STREAMLINE=ON` sky-panning A/B (both high-frequency HDRI and `PhysicalAtmosphere` + clouds) demonstrates measurable sky-detail blurring with `albedo = (0,0,0)` and proves that an exposure-normalized / chromaticity-safe sky albedo guide improves sky PSNR/SSIM without introducing foreground-edge halos or sun-disk clipping.

#### B. Zero Sky Normal (`normal = (0,0,0)` on `!primaryFound`) — **LOW-COST CANDIDATE FOR SLICE 2 `STREAMLINE=ON` A/B**

**Decision**: Keep `(0,1,0)` unchanged in Slice 1 to preserve the existing 7-guide bit-exact equivalence baseline (`TestPrimaryGuidesSplit.py` / `MaterialBaselineTests.cpp`), and schedule zero sky normal (`float4(0, 0, 0, 1)` on `!primaryFound`) as an isolated, low-cost Slice 2 `STREAMLINE=ON` A/B toggle.

**Evidence & Implementation Requirement**:
- Unlike tone-mapped sky albedo, `normal = (0,0,0)` is exposure- and color-space-invariant and matches the DLSS-RR programming guide and `vk_denoise_dlssrr` convention signaling "no surface normal" on background pixels.
- **Mandatory implementation fix if tested**: `SceneGuideOutput.slang:44-45` and `63-64` currently apply `Metallic::safeNormalize(data.normal, float3(0.0, 1.0, 0.0))`, which overwrites `(0,0,0)` back to `(0,1,0)`. Any Slice 2 implementation must conditionally write `float4(0, 0, 0, 1)` on sky misses rather than routing through `safeNormalize(..., float3(0, 1, 0))`.

---

## 4. Slice 2 Execution Plan (`METALLIC_ENABLE_STREAMLINE=ON`, AC1–AC4)

When executing Slice 2 on a `METALLIC_ENABLE_STREAMLINE=ON` build (`metallic-dev` or `metallic-full` with tests enabled on an RTX GPU):

1. **Step A — GPU Screen-Space Mirror Coverage Measurement (AC1)**:
   - Measure per-pixel primary-hit screen coverage of opaque near-perfect metallic surfaces (using exact reference cutoff `m >= 0.999, r <= 0.03165` and relaxed band `m >= 0.98, r <= 0.05`, excluding transmissive/coated/alpha-blended surfaces) along a repeatable 16-frame camera trajectory across:
     1. `Asset/ABeautifulGame/glTF/ABeautifulGame.gltf` (confirming GPU screen-space activation matches source-texel expectation),
     2. `Asset/Sponza/glTF/Sponza.gltf` (measuring actual screen coverage of `mat_13`/`mat_21`), and
     3. A dedicated synthetic opaque metallic-mirror test fixture (planar mirror + 2-bounce mirror corner reflecting animated/textured geometry).
   - Also capture baseline `specularHitDistance`, reflected geometry motion error, and sky-panning behavior before enabling PSR.
2. **Step B — Opt-In 1–2 Bounce Opaque Metallic PSR Prototype (AC2)**:
   - Guard behind an independent `ScenePathTracePass` property `enablePsr` (default `false`), initially scoped to fused/single-sample OpenPBR (rejecting incompatible `splitPrimaryGuides`/`wavefrontPathTrace` combinations explicitly at compile/validate boundaries until compacted mirror-prefix payload support is warranted).
   - Gate strictly on opaque near-perfect metallic surfaces (`base_metalness >= 0.999`, `specular_roughness <= 0.03165`, `transmission_weight <= 0.001`, `coat_weight <= 0.001`, `opacity >= 0.999`, `alphaMode == OPAQUE`), decoupled from `DeltaSpecularSupported = false`.
   - Share **one** deterministic mirror prefix (`maxMirrorBounces = 2`) between sample-0 radiance and replacement guides, tracking: accumulated `throughput`, accumulated `emission`, total `mirrorPathLength`, and composed Householder reflection matrix `H = H_k ... H_1` (`H_i = I - 2 n_i n_i^T` using face-forward mirror normal separated from authored TBN).
   - Emit consistent replacement guides at the first non-mirror exit: virtual world position `P_virt`, virtual normal `H * N_hit`, virtual linear depth `mirrorPathLength + hit.t`, virtual motion vector via `motionVectorToPrevious(P_virt_prev, samplePixel, view)` (keeping actual camera-visible hardware `guideDepth` intact for DLSS-SR/debug consumers), replacement `albedo`/`specularAlbedo`/`roughness`, and post-replacement `specularHitDistance`.
   - **Mandatory Fallbacks**:
     - *Material boundary*: surface fails mirror gate -> terminate prefix, write replacement guides at this surface, continue radiance loop from this vertex with accumulated `throughput` & `emission`.
     - *Max bounce limit (`depth == 2`)*: third surface is still mirror -> stop prefix, write guides at bounce-2 surface (or revert to primary hit if unstable), continue radiance loop normally.
     - *Sky exit*: reflected ray misses -> write sky guides with reflected direction `R(d)` for `skyMotionVectorToPrevious`, `linearDepth = zFar`, `specularHitDistance = 65504.0`, and accumulate `throughput * missRadiance`.
     - *Camera cut / history reset*: when `view.frame.y == 0` or DLSS-RR `reset == true`, emit zero motion vectors cleanly and reset RR temporal history.
3. **Step C — Controlled `STREAMLINE=ON` A/B & AC4 Regressions (AC3 + AC4)**:
   - Same camera trajectory, render/output resolution, `samples = 1`, exposure, `cacheMode`, and `DLSSDPreset::ePresetF`; compare `enablePsr = false` vs `enablePsr = true` (and separately `zeroSkyNormal = false` vs `true`) on mirror-edge stability, temporal RMSE/PSNR vs converged reference, disocclusion recovery frames, and GPU pass time.
   - Verify all 3 AC4 checks pass with PSR off and PSR on:
     - `RHIRendering.dlss_motion_vector_reprojection` (`tests/rhi/DLSSMotionVectorTests.cpp:63-133`)
     - `MetallicEditorDLSSCameraSmoke` (`tests/CMakeLists.txt:217-228`, `tests/editor/RunDLSSCameraSmoke.cmake`)
     - `RHICPU.render_graph_pathtracing_guides_shader_compile` (`tests/rhi/OfflineShaderCompileTests.cpp:343-379`)

---

## 5. Slice 1 Verification Commands

```powershell
# Static codebase contract + shipped-asset mirror audit + documentation link integrity
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/CheckDLSSRRGuideAudit.py --root . --audit-assets

# Unit tests for the audit script (with and without -O)
E:\metallic\.venv\Scripts\python.exe -B tests/perf/TestDLSSRRGuideAudit.py -v
E:\metallic\.venv\Scripts\python.exe -B -O tests/perf/TestDLSSRRGuideAudit.py -v

# Repository hygiene audits
E:\metallic\.venv\Scripts\python.exe -B Tools/CheckRepositoryConventions.py --root .
E:\metallic\.venv\Scripts\python.exe -B Tools/CheckShaderModules.py --root .
E:\metallic\.venv\Scripts\python.exe -B Tools/CheckSceneStreamingBoundary.py
```
