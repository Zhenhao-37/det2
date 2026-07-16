# Single-GPU MoE Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct the HGD training schedule for one GPU and enable the original Stage 2/3 top-2 MoE routing.

**Architecture:** Keep the dual SAR/RGB data flow unchanged. Change only the HGD model config: eight-fold micro-iteration scaling restores 12-epoch sample coverage, eight-step FP16 gradient accumulation restores effective batch 16, and MoE is enabled outside HGD Stage 0.

**Tech Stack:** Python, MMCV Config, PyTorch, MMRotate, pytest

---

### Task 1: Lock the training configuration contract

**Files:**
- Modify: `tests/test_hgd_integration.py`
- Test: `tests/test_hgd_integration.py::test_single_gpu_moe_training_config`

- [x] **Step 1: Add a failing config test**

```python
def test_single_gpu_moe_training_config():
    from mmcv import Config
    cfg = Config.fromfile(str(
        PROJECT_ROOT / 'configs' / 'SM3Det' /
        'SM3Det_hgd_convnext_t.py'))
    assert cfg.model.backbone.MoE_Block_inds == [
        [], [], [0, 2, 4, 6, 8], [0, 2]]
    assert cfg.optimizer_config.type == (
        'GradientCumulativeFp16OptimizerHook')
    assert cfg.optimizer_config.cumulative_iters == 8
    assert cfg.iters_per_epoch == 35644
    assert cfg.runner.max_iters == 427728
    assert cfg.lr_config.step == [285152, 392084]
```

- [x] **Step 2: Run the test and require an assertion failure**

Run: `pytest tests/test_hgd_integration.py::test_single_gpu_moe_training_config -q`

Expected: FAIL because the current config has no MoE, no accumulation, and an eight-GPU iteration schedule.

### Task 2: Apply and verify the one-GPU MoE configuration

**Files:**
- Modify: `configs/SM3Det/SM3Det_hgd_convnext_t.py`
- Test: `tests/test_hgd_integration.py`

- [x] **Step 1: Apply the minimal configuration change**

```python
MoE_Block_inds=[[], [], [0, 2, 4, 6, 8], [0, 2]]

optimizer_config = dict(
    type='GradientCumulativeFp16OptimizerHook',
    cumulative_iters=8,
    loss_scale='dynamic',
    grad_clip=dict(max_norm=35, norm_type=2))

iters_per_epoch = 35644
```

Remove top-level `fp16` so the training API does not replace the cumulative
hook. Keep `lr=1e-4`; existing expressions derive `max_iters`, LR steps,
checkpoint, and evaluation intervals from `iters_per_epoch`.

- [x] **Step 2: Run the focused test**

Run: `pytest tests/test_hgd_integration.py::test_single_gpu_moe_training_config -q`

Expected: PASS.

- [x] **Step 3: Run the integration suite**

Run: `pytest tests/test_hgd_integration.py -q`

Expected: all tests pass.

- [x] **Step 4: Build the configured model and run a synthetic SAR/RGB training forward**

Expected: model builds with MoE parameters; all losses, including `loss_gate`, are finite.

No commit step is included because this workspace has no Git repository.
