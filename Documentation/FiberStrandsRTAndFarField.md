# Fiber & Native Strands: RT Curve Intersection, Far Field Program, Shadows, and Temporal Reprojection

This document records the architecture, contracts, and verification coverage closing the gap between M6 Fiber materials, M7 Native Strands screen visibility, and M8 unified ray execution (Issue #51).

## 1. RT Curve Intersection Backend & Shared Fiber Program

Native strand curves (`StrandSegmentHot` / `StrandSegmentCold`) participate directly in hardware and cross-vendor ray tracing through `SceneAccelerationStructurePass` (`groomCurveMode = "auto" | "lss" | "aabb" | "off"`), `Shaders/Features/Strands/GroomCurveBLAS.slang`, and `Shaders/Modules/ScenePathTracing/StreamSceneRayQuery.slang`:

- **Hardware LSS (`VK_NV_ray_tracing_linear_swept_spheres`)**: `groomCurveMode = "lss"` (selected automatically by `"auto"` when `DeviceCapabilities::rayTracingLinearSweptSpheres` is true) builds a `LIST`-mode LSS BLAS with spherical end caps (`VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_NONE_NV`) tagged with `kGroomRayInstanceIdBit` (`0x00800000u`).
- **Cross-Vendor Procedural AABB Fallback**: `groomCurveMode = "aabb"` builds tight per-segment AABBs and intersects the exact analytical linear-swept-sphere envelope plus hemispherical end caps in `intersectGroomSegmentRay(...)`.
- **Hit Decoding & Frame Contract (`decodeGroomRayHit`)**:
  - Computes normalized axis `tangent`, clamped segment parameter `u = saturate(dot(pos - p0, axis) / dot(axis, axis))`, and root-to-tip `texcoord.x = lerp(params.x, params.y, u)`.
  - Produces a unit cylindrical outward `geometryNormal` orthogonal to `tangent`, with a guaranteed tangent-orthogonal fallback (`tangentOrtho`) even for degenerate head-on cap hits along Z-aligned segments (`tangent == (0, 0, 1)`, `ray.direction == (0, 0, -1)`).
  - Tags `hit.materialIndex = kGroomMaterialIndexBit | (identity.z & 0x7fffffffu)` so `loadSceneMaterial()` routes to `sceneGroomMaterials()` and executes the exact same registered Fiber Material Program (`RTXCRChiang.DOTS` or `RTXCRFarField.DOTS`) used by screen-space `NativeStrands.slang`.
- **Internal Back-Face Semantics**: Procedural `aabb` (`intersectGroomSegmentRay`) evaluates both `tNear` and `tFar`, reporting exit-wall hits (`frontFace = false`) for rays originating inside a curve segment. Hardware `lss` treats closed LSS solids per `VK_NV_ray_tracing_linear_swept_spheres` specification; both `aabb` and `lss` match analytically for external front-side, external rear-side, adjacent segment joint, cap, sub-pixel radius, and root-to-tip queries.

### Verification
- `RHIRendering.groom_visibility_vs_rt_parity_and_reflection`: verifies primary-view silhouette IoU (`> 0.75`) and tone-mapped composite color parity (`overlapTmMAE < 0.12`, `fullFrameTmMAE < 0.05`, luminance ratio `[0.65, 1.55]`) on the same groom under matched point lighting and `RTXCRChiang.DOTS`, plus an off-camera mirror reflection scene where `groomCurveMode = "off"` outputs black (`maxChannel < 1e-4`, `litPixels == 0`) while `"aabb"` and `"lss"` produce strong indirect hair reflection (`litPixels > 200`, `meanLum > 0.005`).
- `RHIRendering.groom_rt_curve_hit_edge_cases` (`tests/rhi/shaders/GroomRayHitProbe.slang`): verifies adjacent segment joints (no seam drop, continuous `u`), unequal-segment root-to-tip monotonicity (`u = 0.05, 0.20, 0.45, 0.80`), hemispherical root/tip caps, past-cap misses, head-on Z-axis cap orthonormal TBN frames, sub-pixel `50 um` radius hits and near-misses, external front/rear-side hits, and internal back-face exit hits across both `aabb` and hardware `lss`.
- Existing regressions `RHIRendering.native_strand_visibility`, `RHIRendering.material_fiber_native_and_stages`, and `RHIRendering.groom_ray_tracing_lss_and_aabb_parity` remain green.

## 2. Registered Far Field Fiber Program & Alternative Absorption Models

`MaterialProgramId::RTXCRFarField = 5` (`"RTXCRFarField.DOTS"`, `Asset/Materials/RTXCRFarField.materialdef`) is registered alongside `RTXCRChiang.DOTS` in the independent `MaterialDomain::Fiber` domain:

| Property | `RTXCRChiang.DOTS` (`id = 2`) | `RTXCRFarField.DOTS` (`id = 5`) |
| --- | --- | --- |
| Domain | `MaterialDomain::Fiber` | `MaterialDomain::Fiber` |
| Capabilities | `rayHit=true`, `visibilityBuffer=false`, `externalLayer=false`, `exactStandalonePdf=false` | `rayHit=true`, `visibilityBuffer=false`, `externalLayer=false`, `exactStandalonePdf=false` |
| Transport | Radiance only (Importance & axial views rejected) | Radiance only (Importance & axial views rejected) |
| Scattering Model | Near-field Chiang 2016 (`hairChiangBSDFEval` / `sampleChiangBSDF`) | Far-field d'Eon 2022 (`hairFarFieldBCSDFEval` / `sampleFarFieldBCSDF`) + artificial diffuse lobe |
| Absorption Models | Fixed `normalizedMelanin` | Selectable `absorptionModel`: `normalizedMelanin`, `color` (`hairBaseColor`), `physicsMelanin` |
| Extra `.material` Fields | None (`kFiberScalars` + `doubleSided`) | `diffuseReflectionWeight` `[0,1]`, `hairBaseColor` `[0,1]^3`, `diffuseReflectionTint` `[0,1]^3`, `absorptionModel` |

### Transport Encoding (Zero `SceneMaterialData` ABI Growth)
`SceneMaterialData` stays 736 bytes (`kSceneMaterialABI` unchanged):
- `textureParams[2]`: explicit `MaterialProgramId` (`2` for `RTXCRChiang`, `5` for `RTXCRFarField`).
- `rtxcrHairBaseColor[3]`: `0.0` for Surface, `1.0` for `RTXCRChiang`, `2.0` for `RTXCRFarField` (normalized on CPU publication).
- `rtxcrHairParams1[3]`: `2.0` selects `kHairAbsorptionModelPhysics` for Fiber (retains `thinFabricGrazing` for Surface).
- `rtxcrHairDiffuseTint[3]`: `1.0` selects `kHairAbsorptionModelColor` for Fiber (retains `thinFabricDenier` for Surface; preserves Groom preset dye weights in `(0, 1]` when `melanin.w <= 1.5`).

`Shaders/Modules/RTXCRFiber.slang` implements `RTXCRFarFieldPreparedClosure`, `RTXCRFarFieldClosure`, and `RTXCRFarFieldMaterialProgram` under the same 3-stage `IFiberMaterialProgram` contract. `Shaders/Modules/ScenePathTracing/SceneFiberPath.slang` dispatches `RTXCRFarFieldMaterialProgram` vs `RTXCRChiangMaterialProgram` cleanly across Standard, OpenPBR, and Wavefront PT paths, and `Shaders/Features/Strands/NativeStrands.slang` respects authored Far Field and all three absorption models in screen-space shading.

### Verification
- `MaterialAssets.FarFieldFiberRoundTripAbsorptionModelsAndDomainValidation` and `MaterialAssets.FarFieldFiberSceneEditsPersistReloadAndValidateTransactionally` (`MetallicSceneTests`): round-trip, inheritance, all 3 absorption models, strict Surface/Chiang/FarField domain exclusion, range validation, and `SceneDocument` sidecar persistence.
- `material_runtime_generations` and `material_strict_opaque_shadow_classification` (`MetallicRHITestsMaterial`): runtime registration, target gating (`RayHitWithFiber`/`StrandVisibility` accepted; `VisibilityBuffer`/`SurfaceRayHit` rejected), and `hasFiberMaterials()` / `strictlyOpaqueShadows() == false`.
- `RHIRendering.material_fiber_far_field_program` (`MetallicRHITestsMaterial`): 256-lane GPU 3-stage oracle matching `hairFarFieldBCSDFEval` (verifying single parameter load, Importance/axial rejection, and unit sampled directions) plus end-to-end Path Tracing `.material` rendering proving `RTXCRFarField.DOTS` is measurably distinguishable from `RTXCRChiang.DOTS` and that `color`, `physicsMelanin`, and `normalizedMelanin` produce distinct HDR outputs.

## 3. Hair Self-Shadow Comparison & Default Policy

`StrandLightingPass` (`Shaders/Features/Strands/NativeStrands.slang`) supports two self-shadow backends:
- **Analytic (`shadowMode = "analytic"`)**: `strandAnalyticShadow` traces the key-light ray against all `segmentCount` segments per layer ($O(S)$ per fragment layer), accumulating exact per-strand transmittance $\prod (1 - \alpha_i)$.
- **Deep Opacity Map (`shadowMode = "deepOpacityMap"`)**: 4-slab `512x512` per-light DOM Atlas (up to 4 scene lights) evaluated in $O(1)$ per layer via `exp(-opticalDepth * shadowDensity)`, supporting multi-light rigs, dual-scattering thickness proxies, and Hair-on-Opaque cast shadows.

### Comparison & Adopted Default
`RHIRendering.groom_shadow_analytic_vs_dom_compare` renders `Asset/Strands/NativeGroom.strands.json` (72 strands / 576 segments) under `shadows = false`, `shadowMode = "analytic"`, `shadowMode = "deepOpacityMap"`, and `shadowMode = "auto"`, archiving `GroomShadow_AnalyticVsDom_Diff4x.png` and `GroomShadowAnalyticVsDom.json` (`attenuationAnalytic`, `attenuationDom`, `coveredHdrMae`, `coveredHdrRmse`, `coveredSrgbMae`, `coveredSrgbRmse`, `autoVsDomMaxDiff`).

- **Adopted Default**: **`shadowMode = "auto"`**, which selects **`deepOpacityMap`** for all production grooms (`segmentCount > 64`) and **`analytic`** for small diagnostic/unit fixtures (`segmentCount <= 64`). DOM scales to 15k–100k+ strands at real-time budgets while preserving multi-light self-shadowing and Hair-on-Opaque contact shadows; `analytic` remains available via explicit runtime selection for small-fixture verification and reference diffs.

## 4. Temporal Reprojection (`Fiber.motion` & `Fiber.identity`) and Occlusion Handling

`StrandTemporalResolvePass` (`Source/Runtime/Render/RenderPass/BuiltinPass/StrandPass.cpp`, `Shaders/Features/Strands/NativeStrands.slang`, wired in `Pipelines/Samples/groom_realtime_strands.metallic_graph.json`) now consumes **both** `Fiber.motion` (`Resolve.strandMotion`) and `Fiber.identity` (`Resolve.strandIdentity`, backed by a ping-pong `RGBA32Uint` history buffer in `TemporalHistoryBank`):

1. **Dual-Velocity Motion Reprojection (`Fiber.motion` + `Fiber.motionVectors`)**:
   - Dense hair core (`baseColor`) reprojects via 3x3 closest-depth dilated unjittered `Fiber.motionVectors` with 5-tap Catmull-Rom history sampling and Karis-tonemapped YCoCg variance AABB clipping.
   - Low-opacity flyaway fringe (`fringeColor`) reprojects independently using the front strand's own pixel velocity from `Fiber.motion.xy` (`oldPixel - currPixel`), keeping moving wisps decoupled from opaque background motion.
2. **Strand-ID Occlusion & Disocclusion Rejection (`Fiber.identity`)**:
   - Each pixel records `uint4(strandId, segLocalId, asuint(u), asuint(coverage))` into the ping-pong identity history.
   - When a strand pixel reprojects to `prevUv`, a 3x3 window in `historyIdentity` is checked for a matching `strandId` with consistent root-to-tip coordinate (`|u_prev - u_curr| <= 0.18`).
   - **Crossing-strand occlusion transition** (no matching `strandId` / `u` in the 3x3 reprojected window): tightens YCoCg clamp (`gamma <= 0.55`) and boosts current-frame weight (`alpha >= 0.75`, fringe `blend >= 0.85`) so a foreground strand sweeping over a contrasting background strand does not drag stale color across the crossing.
   - **Vacated-pixel disocclusion** (`currId.x == 0xffffffffu` while reprojected `historyIdentity.x != 0xffffffffu`): tightens core clamp (`gamma <= 0.50`, `alpha >= 0.85`) and forces immediate fringe wake clearing (`fringeBlend = 1.0`).
   - Camera cuts, resolution changes, frame gaps, and `resetSerial` invalidate color, fringe, and identity history atomically via `TemporalHistoryBank::invalidateAll()`.

### Verification
- `RHIRendering.groom_temporal_motion_identity_reprojection`: crossing-strand motion scene (dark vertical foreground strands swinging across bright golden horizontal background strands) verifying `Fiber.motion` + `Fiber.identity` reprojection match rate (`> 70%`, `meanReprojectedUError < 0.05`) and occlusion/disocclusion transition MAE (`GroomTemporalMotionIdentityMetrics.json`).
- Existing `RHIRendering.groom_temporal_layered_aa` and `RHIRendering.groom_portrait_lumen_hair_taa_compat` remain green.
