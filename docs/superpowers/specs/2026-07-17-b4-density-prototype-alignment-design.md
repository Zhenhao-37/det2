# B4 Density Prototype Alignment Design

## Goal

Extend the existing HGD-SM3Det model through B4: confidence-adaptive HGD
sampling, anti-fold grid regularization, and unpaired class-scale prototype
alignment.

## Scope

- Keep the current SAR/RGB detector heads, FPN, and MoE routing unchanged.
- Estimate per-image HGD confidence from density predictions on the original
  density input and a deterministic 3x3 blurred view.
- Scale each modality's configured maximum `alpha` by that confidence and add
  an L1 density consistency loss.
- Penalize negative sampling-grid Jacobian determinants.
- Align only exact shared labels: SAR/RGB `ship` (0/6), `bridge` (4/2), and
  `harbor` (5/12).
- Assign objects to small/medium/large bins using the existing 32/96 pixel
  thresholds and pull sampled FPN center features toward shared learnable
  class-scale prototypes with a contrastive cross-entropy loss.

## Interfaces

- `HGDStage0` returns the existing losses plus adaptive-alpha diagnostics.
- `ClassScalePrototypeAligner` consumes domain FPN features, GT boxes, GT
  labels, and image metadata and returns one scalar loss.
- `DualSourceDetector` adds `loss_proto_align` only during joint SAR/RGB
  training. Inference behavior is unchanged except for adaptive HGD alpha.

## Verification

- Identity grids have zero fold loss; folded grids have positive fold loss.
- Tensor-valued per-image alpha produces bounded grids and remains
  differentiable.
- Density disagreement reduces alpha and produces a finite consistency loss.
- Shared prototype loss is finite, differentiable, and ignores non-shared
  classes.
- Existing HGD integration tests remain green.
