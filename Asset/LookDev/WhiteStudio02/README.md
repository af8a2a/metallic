# White Studio 02 — Calibrated LookDev HDRI

- **Source**: [Poly Haven — White Studio 02](https://polyhaven.com/a/white_studio_02)
- **Author**: Grzegorz Wronkowski
- **License**: CC0 (Public Domain)
- **Files**:
  - `white_studio_02_4k.exr` — 4096×2048 linear Rec.709 (D65) FP16 OpenEXR environment map.
  - `white_studio_02_colorchart_ref.exr` — Linear Rec.709 X-Rite ColorChecker Classic reference capture for studio calibration.
- **Calibration** (Metallic UV convention, `rotationDegrees = 270.0`, `colorSpace = "lin_rec709"`):
  - At manual `EV100 = 0.0`: `intensity = 0.924192` (`E_front = pi`, diffuse reflectance `rho` exposes to `rho`).
  - At physical studio `EV100 = 9.0` (f/8, 1/8 s, ISO 100): `intensity = 473.1863` (`E_up ≈ 1855 lux`, `E_front ≈ 1609 lux`).
