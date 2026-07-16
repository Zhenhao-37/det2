# HGD Paper-Formula Alignment Design

## Goal

Align the migrated HGD core with the formulas and hyperparameters reported in
"Hybrid Gaussian Deformation for Efficient Remote Sensing Object Detection."
This aligns HGD behavior, not the surrounding detector architecture: the local
model remains a dual-source ConvNeXt detector rather than the paper's ResNet50
framework.

## Density Supervision

- Predict the density map at a fixed `256 x 256` resolution.
- Classify boxes by area: small at `area <= 32^2`, medium at
  `32^2 < area <= 96^2`, and large above `96^2` input pixels.
- Use isotropic Gaussian standard deviations `20`, `40`, and `60` on the
  density map for small, medium, and large boxes respectively.
- Center each Gaussian on the box center and restrict its contribution to the
  box region, matching the paper's indicator term. HBB masks are axis-aligned;
  OBB masks use the annotated angle.
- Sum contributions where boxes overlap. Empty images produce an all-zero map.

## Grid Generation And Sampling

- Use the paper's hybrid radial kernel:
  `K = G(sigma=100) - 0.2 * G(sigma=20)`.
- Interpret `100` and `20` as standard deviations, as specified by the paper's
  covariance formula, rather than as FWHM values used by the released code.
- Use a `65 x 65` kernel, corresponding to maximum neighborhood distance 32.
- Normalize the positive kernel for numerical stability; scalar normalization
  cancels in the weighted-coordinate ratio.
- Blend the density-derived grid with the regular grid using `alpha=0.02` for
  both SAR and RGB.
- Produce a fixed `512 x 512` deformed image, as reported in the paper.

## Optimization

- Use MSE density supervision with weight `0.1`.
- Apply L2 spatial smoothness to the sampling grid with weight `0.5`.
- Disable the migrated flow regularizer; registration remains trained by the
  downstream detection losses, matching the paper.

## SAR Boundary

Keep the existing SAR statistics-aware prefilter before HGD sampling. It is a
project-specific extension, not part of the original paper. Therefore future
write-ups may claim that the HGD core follows the paper formula, but must not
claim an exact end-to-end HGDNet reproduction.

## Verification

- Unit-check small, medium, and large density targets and HBB/OBB masks.
- Unit-check the hybrid kernel shape, radial symmetry, positivity, and center
  value relative to nearby values.
- Check that SAR and RGB samplers output `512 x 512` images and bounded grids.
- Parse the production config and assert all paper-aligned values.
- Run the existing HGD integration tests and one mixed SAR/RGB training
  forward with finite losses.
