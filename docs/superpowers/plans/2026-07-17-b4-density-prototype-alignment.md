# B4 Density Prototype Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add confidence-adaptive HGD sampling, anti-fold regularization, and unpaired class-scale prototype alignment to the current dual-source detector.

**Architecture:** Extend the existing HGD module with two small functional losses and tensor-valued alpha. Add one detector-local prototype aligner that samples FPN features at GT centers and classifies them against shared class-scale prototypes; leave MoE and task heads unchanged.

**Tech Stack:** Python, PyTorch, MMRotate/MMCV configuration, pytest.

---

### Task 1: Adaptive HGD and anti-fold loss

**Files:**
- Modify: `mmrotate/models/backbones/hgd_modules.py`
- Modify: `mmrotate/models/backbones/hgd_convnext.py`
- Test: `tests/test_hgd_integration.py`

- [ ] Add failing tests for tensor-valued alpha, grid fold loss, and confidence-scaled alpha.
- [ ] Run `python -m pytest tests/test_hgd_integration.py -k "tensor_alpha or fold or adaptive_alpha" -q` and confirm failures are caused by missing behavior.
- [ ] Add `grid_fold_loss`, density consistency, tensor alpha broadcasting, and B2/B3 configuration plumbing.
- [ ] Re-run the focused tests and require all to pass.

### Task 2: Shared class-scale prototypes

**Files:**
- Modify: `mmrotate/models/detectors/dual_source_detector.py`
- Test: `tests/test_hgd_integration.py`

- [ ] Add failing tests that require finite gradients for exact shared labels and zero loss for unmatched labels.
- [ ] Run `python -m pytest tests/test_hgd_integration.py -k "prototype" -q` and confirm failures are caused by the missing aligner.
- [ ] Add `ClassScalePrototypeAligner` and inject `loss_proto_align` into joint training.
- [ ] Re-run the focused tests and require all to pass.

### Task 3: Production configuration and regression verification

**Files:**
- Modify: `configs/SM3Det/SM3Det_hgd_convnext_t.py`
- Test: `tests/test_hgd_integration.py`

- [ ] Extend the config test with adaptive HGD weights and exact class-pair assertions; run it and confirm failure.
- [ ] Configure `consistency=0.05`, `fold=0.1`, prototype loss weight `0.1`, temperature `0.1`, and the three exact class mappings.
- [ ] Run `python -m pytest tests/test_hgd_integration.py -q` and require the complete integration suite to pass.
- [ ] Inspect `git diff --check` and `git status --short`; do not commit unless explicitly requested.
