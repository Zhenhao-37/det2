# B4-v2 DSO and Region Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make B4 produce a stable training signal for SAR/optical shared classes and improve small-target alignment before adding the separate anisotropic geometry stage.

**Architecture:** Restore the existing SM3Det dynamic learning-rate hook as a controlled training baseline. Replace free-running class-scale prototypes with detached EMA anchors and add scale-dependent multi-point region pooling, while keeping detector heads and HGD sampling unchanged.

**Tech Stack:** PyTorch, MMDetection/MMRotate, existing `mmrotate.core.hook.dynamic_lr`, pytest.

---

### Task 1: Restore DSO as a controlled configuration baseline

**Files:**
- Modify: `configs/SM3Det/SM3Det_hgd_convnext_t.py:179-185`
- Test: `tests/test_hgd_integration.py`

- [ ] **Step 1: Add a failing configuration assertion**

Assert that the HGD configuration uses `policy='dynamic'`, the SM3Det extra arguments, and explicit SAR/RGB/HGD/prototype loss-to-submodule mappings.

- [ ] **Step 2: Run the focused configuration test and verify it fails**

Run: `pytest tests/test_hgd_integration.py -k dso -q`

Expected: FAIL because the current configuration uses `policy='step'` and has no `reweight_losses` mapping.

- [ ] **Step 3: Copy the existing SM3Det DSO policy into the HGD config**

Use the already-supported `mmrotate.core.hook.dynamic_lr.DynamicLrUpdaterHook`; do not implement a second optimizer hook. Map SAR losses to `sar_bbox_head`, RGB RPN/ROI losses to their existing heads, and auxiliary HGD/prototype losses to `backbone`/`prototype_aligner` only if the hook accepts those module names without changing runtime code.

- [ ] **Step 4: Run the focused configuration test**

Run: `pytest tests/test_hgd_integration.py -k dso -q`

Expected: PASS and the config parses without changing the forward graph.

### Task 2: Add tests for stable EMA prototype anchors

**Files:**
- Modify: `mmrotate/models/detectors/dual_source_detector.py:10-106`
- Test: `tests/test_hgd_integration.py`

- [ ] **Step 1: Write failing tests**

Cover three behaviors: prototype anchors are buffers rather than optimizer parameters; a forward pass updates EMA anchors without gradients; SAR/RGB features still receive gradients from the alignment loss.

- [ ] **Step 2: Run the tests and verify the new behaviors fail**

Run: `pytest tests/test_hgd_integration.py -k 'prototype and ema' -q`

Expected: FAIL because the current implementation stores `self.prototypes` as an `nn.Parameter` and has no EMA update.

- [ ] **Step 3: Implement detached EMA anchors**

Keep the existing nine class-scale slots. Update each valid slot from the detached batch feature mean using a configured momentum and sample count; compute the training loss against detached anchors so the loss updates FPN/backbone features instead of allowing free prototype parameters to absorb the domain gap.

- [ ] **Step 4: Add a class-separation term without a new queue**

Use the existing normalized logits and cross-entropy target. Add a small margin only between active class-scale slots in the current batch; return zero for batches with fewer than two active slots.

- [ ] **Step 5: Run the prototype tests**

Run: `pytest tests/test_hgd_integration.py -k 'prototype' -q`

Expected: PASS; no prototype parameter appears in `model.parameters()`, and feature gradients remain finite.

### Task 3: Add scale-dependent region pooling for small targets

**Files:**
- Modify: `mmrotate/models/detectors/dual_source_detector.py:55-87`
- Test: `tests/test_hgd_integration.py`

- [ ] **Step 1: Write failing pooling tests**

Verify small boxes produce multiple normalized sampling points, medium boxes produce center-plus-boundary points, and large boxes retain center sampling. Verify all points stay inside the image and output dimensions remain unchanged.

- [ ] **Step 2: Run the pooling tests and verify they fail**

Run: `pytest tests/test_hgd_integration.py -k 'region or pooling or sampling_points' -q`

Expected: FAIL because `_domain_samples` currently samples one box center per instance.

- [ ] **Step 3: Implement the smallest scale-aware sampler**

For each common object, generate normalized points from the existing box geometry: a 3x3 grid for small objects, center plus four edge midpoints for medium objects, and center for large objects. Average sampled features per object before assigning the existing class-scale target.

- [ ] **Step 4: Run focused pooling and integration tests**

Run: `pytest tests/test_hgd_integration.py -k 'region or pooling or sampling_points or prototype' -q`

Expected: PASS with finite losses and gradients.

### Task 4: Wire only explicit B4-v2 configuration fields

**Files:**
- Modify: `configs/SM3Det/SM3Det_hgd_convnext_t.py:34-39`
- Test: `tests/test_hgd_integration.py`

- [ ] **Step 1: Add failing config assertions**

Assert explicit `ema_momentum`, `min_anchor_count`, `small_pool_grid`, `medium_pool_edges`, and `class_margin` values.

- [ ] **Step 2: Add the fields with conservative defaults**

Use EMA momentum `0.99`, minimum anchor count `1`, small grid `3`, medium edge points enabled, and class margin `0.05`; keep `loss_weight=0.1` until the short proxy run confirms the signal is stable.

- [ ] **Step 3: Run all integration tests**

Run: `pytest tests/test_hgd_integration.py -q`

Expected: all existing HGD, dtype, configuration, prototype, and detector-build tests pass.

### Task 5: Short training verification before geometry alignment

**Files:**
- Modify: `configs/SM3Det/SM3Det_hgd_convnext_t.py` only for the proxy schedule
- Inspect: `work_dirs/20260717_110809-有MOE-B4.log`

- [ ] **Step 1: Run a fixed-seed proxy baseline with DSO and B4-v2 disabled**

Use the same stratified subset, seed, and checkpoint for the control and variant; record SAR `bbox_mAP`, `AP_s`, `AP_m`, `AP_l`, and DOTA `mAP`.

- [ ] **Step 2: Run the B4-v2 variant for the same iterations**

Confirm `loss_proto_align` no longer collapses immediately to zero and compare small-target AP first.

- [ ] **Step 3: Keep or revert based on paired evidence**

Keep B4-v2 only if SAR `AP_s` improves beyond the control run variation without reducing DOTA mAP; otherwise revert the region-pooling part before starting anisotropic geometry alignment.

