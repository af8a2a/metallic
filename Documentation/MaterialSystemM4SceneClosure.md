# M4 scene closures

`Slab.Surface` compiles v3 Value IR into a surface program used by path tracing (PT) and visibility buffer (VBuffer) shading. [CoatedSlab.material](../Asset/Materials/Examples/CoatedSlab.material) uses [SlabDielectricLayer.materialdef](../Asset/Materials/SlabDielectricLayer.materialdef). The example exposes substrate albedo, coat IOR, roughness, thickness and RGB absorption in slots 0 through 4. For M5 authoring frontends, multi-material batch workflows, constrained custom closure registration (`OrenNayar`), and the explicit non-goal of arbitrary native Slang module loading, see [MaterialSystemM5MaterialGraph.md](MaterialSystemM5MaterialGraph.md).

## Execution boundaries

| Feature | Status | Contract |
| --- | --- | --- |
| Single Slab | Implemented | One-sided reflection with diffuse, anisotropic GGX and fuzz. The legacy `reflectance` input selects diffuse without a specular lobe. |
| Horizontal Mix | Implemented | Two scattering functions with independent tangent-space normals and a common geometric frame. Constant weight endpoints discard the unreachable branch. |
| Ordinary Layer | Implemented | Two Slabs with up to two bases. Symmetric attenuation uses directional albedo and the two external path lengths. |
| Ordinary trees with three or four Slabs | Implemented with reduction | Bounded subtrees reduce into the two records. Reflection reports `reduced=true`. Reduction is an approximation. |
| Dielectric Layer | Implemented | A single `dielectricCoat` over a diffuse Slab. Both leaves must share the same normal basis. Their common `normalTS` may be explicit. |
| Coating inside a Mix, reversed, nested or over specular or fuzzy substrates | Rejected | The dielectric backend requires two leaves and one Layer. No reduction is permitted. |
| Different normals on the dielectric interface and substrate | Rejected | The refracted paths assume parallel surfaces. Ordinary Mix and Layer may still use different normals. |
| Multiple inter-layer reflections, rough transmission, thin-film interference and volume scattering | Unsupported | The coat evaluates one downward and one upward traversal. No controls for additional scattering are accepted. |
| OPAQUE and MASK | Implemented | MASK coverage is evaluated separately from surface scattering. |
| BLEND, transmission to the exterior, diffuse transmission and unlit | Rejected | These are outside the lit reflective Slab program contract. A coated substrate remains opaque. |
| Fiber inside a Surface tree | Rejected | Fiber uses projected scattering. Combining it would require a shared measure and sampling contract. Separate Surface and Fiber hits can coexist in a scene. |

The graph node `DielectricCoat`, the SDK call below and the v3 `dielectricCoat` operator use the same Value IR. For a physical Slab graph node used as the substrate, set both `f0` and `f90` to zero and keep `fuzzWeight` zero.

```slang
Material evaluate()
{
    let top = dielectricCoat(parameter(1), parameter(2), parameter(3), parameter(4));
    return layer(top, slab(parameter(0), 0));
}
```

IOR is relative to air in [1, 3], roughness is in [0, 1], thickness is in [0, 1000] mm and absorption is in [0, 1000] per mm. Constant inputs outside those domains fail compilation. Per-hit expressions are bounded to the same domains. Absorption coefficients are working-RGB data, while substrate reflectance follows the usual linear Rec.709 color conversion.

## Budgets and diagnostics

`RealtimeBackendProfile` defaults to four scattering occurrences, three operators, two distinct normal bases, layer depth two and 224 payload bytes. A repeated subtree counts once per scattering occurrence. A tighter two-record, one-operator profile rejects a three-record, two-operator, two-basis tree with `RealtimeBackendProfile: maxClosures exceeded`. Increasing just the closure limit reports `maxOperators`. Basis, depth and payload errors name their respective limits. A valid graph inside those limits can still fail the execution contract, for example with `DualSlabClosure: dielectric coat requires exactly one Layer with two leaves, no subtree reduction`.

The shader payload is 112 bytes for SingleSlab and 224 for DualSlab. The upload packet remains 208 bytes. `control.w` holds the coat IOR or zero for ordinary Slabs. The dielectric leaf derives achromatic normal reflectance and optical depth from the source inputs. The signature retains the distinction between thickness and absorption even when their product is equal.

## Dielectric model

For exterior cosines $\mu_i,\mu_o>0$, relative IOR $n$, thickness $d$ and absorption $\sigma$, let $c(\mu)=\sqrt{1-(1-\mu^2)/n^2}$ be the transmitted cosine. Use the unpolarized [Fresnel equations and Snell's law](https://pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission) for $F(\mu,n)$. At $n=1$ the implementation uses $F=0$ and $c=\mu$ directly. Each leg includes [Beer transmittance](https://pbr-book.org/4ed/Volume_Scattering/Transmittance).

$$
T(\mu) = \frac{1-F(\mu,n)}{n}\exp\left(-\frac{\sigma d}{c(\mu)}\right)
$$

$$
f = \frac{F(|\omega_o \cdot h|, n) D(h) G_2(\omega_i, \omega_o)}{4\mu_i\mu_o}
    + T(\mu_i) T(\mu_o) \frac{\rho_{base}}{\pi}
$$

The first term uses single-scattering [GGX reflection](https://pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF), height-correlated Smith masking and $\alpha=\max(0.002, r^2)$. For unit vectors, half the length of their sum is the symmetric half-angle cosine. This avoids a direction-dependent rounding error near grazing index match. The second term uses the macroscopic interface for refraction. Together the two factors of $1/n$ account for the change of projected solid angle. Light enters and exits through the same side, so the continuation is a reflection with exterior `eta=1`. Internal bounces and their energy are omitted.

The sampler mixes visible GGX normals with cosine sampling. It estimates the coat weight from outgoing Fresnel and the substrate weight from the luminance of $\rho_{base} T(\mu_o)^2$. The returned density is the same mixture evaluated at the sampled direction. A [below-horizon microfacet reflection](https://pbr-book.org/4ed/Reflection_Models/Conductor_BRDF) terminates with zero throughput. Its probability remains part of the distribution. Normal incidence on a white conductor at $r=0.5$ rejects $\alpha^2/(1+\alpha^2)=1/17$ of samples, or 241 of the 4096 stratified radii.

## Reproduction

From the repository root, use compatible configured binaries. Replace `build` with the configured tree. The two Vulkan modes need separate output directories.

```powershell
& build/tests/MetallicSceneTests.exe '--gtest_filter=MaterialGraph.*:MaterialAssets.*'
foreach ($mode in 'mapped', 'native') {
    $env:METALLIC_SLANG_DESCRIPTOR_MODE = $mode
    & build/tests/MetallicRHITests.exe --rhi-bindless --rhi-validation --output-dir ".tmp/slab-$mode" '--gtest_filter=*material_closure_ir*:*material_slab_furnace_sample_render:*material_value_closure_ir:*material_value_closure_scene'
}
```

* `SlabEnergy.txt` reports 4096 samples for each of three view cosines (1, 0.5, 0.01). The eight dielectric cases include index match, near match, zero thickness, colored absorption, maximum optical depth, a black substrate and the upper IOR endpoint. Each RGB triple gives sampled energy, equal-area hemisphere integration and the double-precision reference. The CPU uses a separate 256 by 512 midpoint rule in $\mu=u^2$ and $\phi=\pi(1-v^2)$ with azimuthal symmetry.
* All three dielectric estimates must lie in [0, 1.00001]. Absolute errors against the CPU are below 0.001 for importance sampling and 0.002 for the golden-angle quadrature. The hemisphere PDF integral plus rejected fraction must be within 0.004 of one. Sample versus eval and reciprocity use $10^{-4}+10^{-3}|f|$. The legacy GGX and fuzz cases retain a separate 1.03 limit for approximate directional-albedo tables.
* `DielectricLayer.json` summarizes 128 by 128 linear RGB frames from a one-bounce direct-light comparison with stable geometry, environment off, accumulation off and shadows disabled. Error is $\|A-B\|_1/\|A\|_1$ over RGB with PT as $A$. The clear and absorbing images and their signed difference must each agree within 6%. The difference must also agree within 2% over more than 500 pixels where both paths change by more than $10^{-5}$ in RGB L1. Each path must lose at least 2% of frame energy when thickness increases. Binned versus unbinned VBuffer and each path's zero-thickness, index-matched versus bare-substrate error must be below $10^{-5}$. These are scene-space comparisons and include visibility differences between the two primary paths.
