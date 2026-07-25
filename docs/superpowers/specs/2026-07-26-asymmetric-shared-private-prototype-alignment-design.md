# Asymmetric Shared-Private Prototype Alignment Design

## Status

Approved for design by the user on 2026-07-26. This document defines the
implementation boundary; it does not claim the method has been experimentally
validated or is globally novel.

## Problem and Evidence

B4-v2 improves full-data SAR detection but reduces RGB detection relative to
B4. The verified B4 reference metrics are SAR mAP `0.5268` and RGB standard
mAP `0.4591`.

The five proxy10 experiments isolate prototype weight and rotated prototype
pooling:

| Setting | SAR mAP | RGB mAP | RGB AP50 | RGB AP75 |
|---|---:|---:|---:|---:|
| weight 0.10, no rotation | 0.1776 | 0.2386 | 0.5340 | 0.1704 |
| weight 0.00, no rotation | 0.1568 | 0.2422 | 0.5320 | 0.1758 |
| weight 0.05, no rotation | 0.1731 | 0.2504 | 0.5433 | 0.1893 |
| weight 0.05, rotation | 0.1658 | 0.2504 | 0.5376 | 0.1934 |
| weight 0.10, rotation | 0.1746 | 0.2424 | 0.5308 | 0.1770 |

These results support three bounded conclusions:

- Prototype alignment is useful for SAR; removing it causes the largest SAR
  drop.
- Weight `0.10` is too strong for the current shared representation; `0.05`
  gives the best SAR/RGB trade-off.
- Rotated prototype pooling has mixed effects and is not part of this design.

The proxy experiments use 10% training data, three epochs, and one seed. They
support the design direction but do not prove a unique cause for the full-data
RGB regression.

## Goals

- Exceed the original B4 full-data metrics on both modalities:
  - SAR mAP greater than `0.5268`.
  - RGB standard mAP greater than `0.4591`.
- Preserve the existing HGD, ConvNeXt-MoE, FPN, and detector heads.
- Prevent prototype-loss gradients from modifying RGB features or the shared
  backbone.
- Keep added parameters and training memory below 5% of B4-v2.
- Keep inference behavior deterministic and avoid prototype-state dependency
  during inference.

## Non-Goals

- Replacing the circular HGD kernel with an anisotropic Gaussian.
- Adding a new optimizer, gradient surgery framework, teacher detector, or
  extra detection head.
- Enabling rotated prototype pooling.
- Claiming literature-level novelty before a separate literature review.

## Architecture

### Shared features

The existing backbone and FPN continue to produce domain batches of
256-channel feature pyramids:

```text
SAR/RGB -> HGD -> shared ConvNeXt-MoE -> shared FPN -> F_shared
```

The shared backbone remains trainable by SAR/RGB detection losses and existing
HGD/MoE auxiliary losses. Prototype loss must not update it.

### Lightweight private adapters

Add one residual bottleneck adapter for each modality and FPN level:

```text
Adapter(x) = Conv1x1(256 -> 64) -> GELU -> Conv1x1(64 -> 256)
F_detect = F_shared + Adapter(F_shared)
```

The final convolution is zero-initialized so the initial detector is exactly
the existing B4-v2 feature path. Both detection losses train the shared
backbone and their own modality adapter.

With five FPN levels and two modalities, the adapters add approximately
`0.331M` parameters before optional normalization parameters. The actual
percentage must be measured against the built model before training.

### RGB teacher prototypes

Only exact shared class mappings remain active:

```text
SAR/RGB: ship (0/6), bridge (4/2), harbor (5/12)
```

RGB shared features are sampled using the current non-rotated, scale-aware
pooling. The sampled vectors are detached and update EMA class-scale
prototypes. RGB receives no prototype-loss gradient.

### SAR student alignment

The SAR prototype path must isolate the shared backbone:

```text
base = stop_gradient(F_shared_sar)
F_proto_sar = base + Adapter_sar(base)
L_proto = CE(F_proto_sar, stop_gradient(RGB_EMA_prototypes))
```

Consequently, prototype loss updates only the SAR adapter. The same SAR
adapter is used without detaching inputs in the detection path, where normal
SAR detection loss can still update both the adapter and shared backbone.

This gradient boundary is mandatory. Detaching only RGB features would be
insufficient because SAR prototype gradients would still modify shared
backbone parameters and indirectly affect RGB.

## Data Flow

```text
                         +-> RGB EMA prototypes (detached)
RGB shared FPN ----------+
                         +-> RGB adapter -> RGB detector

SAR shared FPN ----------+-> SAR adapter -> SAR detector
       detached copy ----+-> SAR adapter -> prototype loss
```

The prototype branch runs only during joint SAR/RGB training. Inference uses
the shared features and modality adapters but not the EMA prototypes.

## Loss

The training objective is:

```text
L = L_sar_det
  + L_rgb_det
  + 0.05 * L_sar_to_rgb_proto
  + L_hgd
  + L_moe_gate
```

Prototype loss remains excluded from dynamic learning-rate reweighting. Its
weight is fixed at `0.05`, as supported by the proxy experiment.

## Minimal Configuration Interface

Reuse the existing `prototype_align` configuration and add only settings that
are required for ablation:

```python
model = dict(
    private_adapter_channels=64,
    prototype_align=dict(
        loss_weight=0.05,
        rotate_sampling=False,
        rgb_teacher=True,
        detach_shared=True))
```

No general adapter framework or multiple alignment modes are introduced.

## Implementation Boundary

Keep the implementation in the fewest existing files:

- `mmrotate/models/detectors/dual_source_detector.py`
  - build per-domain/per-level adapters;
  - expose shared and detection features;
  - update prototypes from detached RGB vectors;
  - compute SAR-only prototype loss through the detached adapter path.
- `configs/SM3Det/SM3Det_hgd_convnext_t_asym_private.py`
  - inherit the B4-v2 configuration;
  - set adapter width, prototype weight, and gradient-isolation flags;
  - leave the B4-v2 reference configuration unchanged.
- `tests/test_hgd_integration.py`
  - add focused gradient, shape, prototype-update, and parameter checks.

Do not create new framework files unless the detector file becomes
unreadable during implementation.

## Verification

The smallest required automated checks are:

1. A prototype-only backward pass gives:
   - non-zero gradient on the SAR adapter;
   - no gradient on the RGB adapter;
   - no gradient on shared backbone/FPN parameters.
2. RGB samples update EMA prototype buffers; SAR samples do not update them.
3. SAR/RGB detection backward passes update their adapter and shared network.
4. Adapter output shapes exactly match all five FPN input shapes.
5. Zero-initialized adapters initially preserve the original feature tensors.
6. Added parameter count is below 5% of the existing B4-v2 model.
7. Existing HGD, MoE, detector-build, and prototype tests remain green.

## Experimental Validation

Use the same data, seed, schedule, and evaluator for every comparison:

| Experiment | Purpose |
|---|---|
| B4-v2, weight 0.05, no rotation | evidence-backed control |
| control + both adapters, prototype off | isolate private capacity |
| control + SAR adapter and asymmetric prototype | isolate the gradient-protected alignment path |
| asymmetric prototype + SAR/RGB adapters | proposed complete method |

The complete method succeeds only if the full-data final checkpoint exceeds
both B4 thresholds. Proxy results may select configurations but cannot satisfy
the success criterion.

Track RGB shared classes and RGB non-shared-class mean separately. An overall
RGB improvement that hides a large non-shared-class regression is not a
successful result.

## Risks

- RGB-only EMA anchors may encode optical-domain bias and weaken SAR classes.
  Keep weight `0.05`; do not increase it without evidence.
- Zero-initialized adapters can learn slowly. This is acceptable initially;
  change initialization only if adapter gradients are verified but remain
  ineffective.
- Dynamic learning rate and FP16 may still produce `grad_norm: nan` log
  records. Completion requires finite total loss and stable evaluation, but
  the gradient-norm logging issue should be reported separately.
- The method is an internal architectural innovation. A literature review is
  required before claiming it as a novel research contribution.
