# HGD Paper-Formula Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align the migrated HGD core parameters and formulas with the HGDNet paper while retaining the explicitly documented SAR prefilter extension.

**Architecture:** Keep the existing dual-source detector and HGD Stage-0 boundary. Replace density supervision and coordinate aggregation with the paper formulas, expose fixed paper settings through the existing backbone configuration, and verify them with focused integration tests.

**Tech Stack:** Python, PyTorch, MMCV/MMRotate, pytest

---

### Task 1: Paper-Formula Contract Tests

**Files:**
- Modify: `tests/test_hgd_integration.py`

- [x] Add tests asserting fixed 256 density resolution, scale sigmas 20/40/60, box masks, 65x65 hybrid kernel, alpha 0.02, 512 output, and loss weights 0.1/0.5/0.
- [x] Run `pytest tests/test_hgd_integration.py -q` and confirm the new tests fail against the current implementation.

### Task 2: HGD Core Alignment

**Files:**
- Modify: `mmrotate/models/backbones/hgd_modules.py`
- Modify: `mmrotate/models/backbones/hgd_convnext.py`
- Modify: `configs/SM3Det/SM3Det_hgd_convnext_t.py`

- [x] Implement area-aware isotropic Gaussian targets with sigmas 20/40/60 and HBB/OBB masks.
- [x] Implement `K = G(100) - 0.2 * G(20)` on a 65x65 neighborhood and use it in both modality samplers.
- [x] Use density size 256, fixed deformed output 512, alpha 0.02, and loss weights map/grid/flow = 0.1/0.5/0.
- [x] Run the focused tests and confirm they pass.

### Task 3: Documentation And Verification

**Files:**
- Modify: `docs/zh_cn/hgd_sa_agd.md`

- [x] Update formulas and explicitly identify the SAR prefilter as an extension outside the paper-aligned HGD core.
- [x] Run `pytest tests/test_hgd_integration.py -q`.
- [x] Build the production config and run the existing mixed SAR/RGB CUDA forward check when CUDA is available.
