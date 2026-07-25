# Asymmetric Shared-Private Prototype Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add gradient-isolated RGB-teacher/SAR-student prototype alignment and lightweight modality-private FPN adapters so full-data SAR mAP exceeds `0.5268` and RGB standard mAP exceeds `0.4591`.

**Architecture:** Keep HGD, the shared ConvNeXt-MoE backbone, FPN, and detector heads unchanged. Add zero-initialized residual adapters after FPN; detection losses train the shared network and private adapters, while prototype loss uses detached shared features so it updates only the SAR adapter. Detached RGB shared features update EMA class-scale prototypes and receive no prototype gradient.

**Tech Stack:** Python, PyTorch, MMDetection/MMRotate configuration system, pytest.

---

## File Structure

- Modify `mmrotate/models/detectors/dual_source_detector.py`
  - add the residual adapter;
  - add RGB-teacher prototype behavior;
  - route detection and prototype features through separate gradient paths.
- Modify `tests/test_hgd_integration.py`
  - verify adapter identity, prototype ownership, gradient isolation, detector
    gradients, configuration, and parameter budget.
- Create `configs/SM3Det/SM3Det_hgd_convnext_t_proto05.py`
  - full-data evidence-backed control.
- Create `configs/SM3Det/SM3Det_hgd_convnext_t_private_only.py`
  - both private adapters without prototype alignment.
- Create `configs/SM3Det/SM3Det_hgd_convnext_t_asym_sar.py`
  - SAR adapter plus asymmetric prototype alignment.
- Create `configs/SM3Det/SM3Det_hgd_convnext_t_asym_private.py`
  - proposed complete method with SAR/RGB adapters.

Do not modify the existing B4-v2 configuration or HGD Gaussian implementation.

---

### Task 1: Add the zero-initialized residual adapter

**Files:**
- Modify: `tests/test_hgd_integration.py`
- Modify: `mmrotate/models/detectors/dual_source_detector.py:1-7`

- [ ] **Step 1: Write the failing identity-and-shape test**

Add to `tests/test_hgd_integration.py`:

```python
def test_private_feature_adapter_starts_as_identity():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ResidualFeatureAdapter

    adapter = ResidualFeatureAdapter(256, 64)
    feature = torch.randn(2, 256, 8, 8, requires_grad=True)

    output = adapter(feature)

    assert output.shape == feature.shape
    assert torch.equal(output, feature)
    output.sum().backward()
    assert adapter.layers[-1].weight.grad is not None
```

- [ ] **Step 2: Run the test and verify the missing class failure**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py::test_private_feature_adapter_starts_as_identity -q
```

Expected: FAIL because `ResidualFeatureAdapter` cannot be imported.

- [ ] **Step 3: Implement the minimal adapter**

Add after the imports in `dual_source_detector.py`:

```python
class ResidualFeatureAdapter(nn.Module):

    def __init__(self, channels=256, hidden_channels=64):
        super().__init__()
        if channels < 1 or hidden_channels < 1:
            raise ValueError('adapter channels must be positive')
        self.layers = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, feature):
        return feature + self.layers(feature)
```

- [ ] **Step 4: Run the focused test**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py::test_private_feature_adapter_starts_as_identity -q
```

Expected: PASS.

- [ ] **Step 5: Commit the adapter**

```powershell
git add mmrotate/models/detectors/dual_source_detector.py tests/test_hgd_integration.py
git commit -m "feat: add private FPN residual adapter"
```

---

### Task 2: Make prototype alignment RGB-teacher/SAR-student

**Files:**
- Modify: `tests/test_hgd_integration.py`
- Modify: `mmrotate/models/detectors/dual_source_detector.py:9-194`

- [ ] **Step 1: Write the failing asymmetric prototype test**

Add to `tests/test_hgd_integration.py`:

```python
def test_rgb_teacher_updates_prototype_without_rgb_gradient():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ClassScalePrototypeAligner

    aligner = ClassScalePrototypeAligner(
        in_channels=4,
        class_pairs=((0, 6), (4, 2)),
        scale_thresholds=(4.0, 8.0),
        loss_weight=0.05,
        ema_momentum=0.5,
        rgb_teacher=True)
    sar = torch.zeros(1, 4, 8, 8, requires_grad=True)
    rgb = torch.zeros(2, 4, 8, 8, requires_grad=True)
    with torch.no_grad():
        sar[:, 0] = 1
        rgb[0, 1] = 1
        rgb[1, 2] = 1
    features = dict(sar=(sar,), rgb=(rgb,))
    boxes = dict(
        sar=[torch.tensor([[2., 2., 3., 3.]])],
        rgb=[torch.tensor([[3., 3., 3., 3., 0.]]),
             torch.tensor([[3., 3., 3., 3., 0.]])])
    labels = dict(
        sar=[torch.tensor([0])],
        rgb=[torch.tensor([6]), torch.tensor([2])])
    metas = dict(
        sar=[dict(img_shape=(8, 8, 3))],
        rgb=[dict(img_shape=(8, 8, 3)), dict(img_shape=(8, 8, 3))])

    loss = aligner(features, boxes, labels, metas)
    loss.backward()

    assert torch.allclose(
        aligner.prototypes[0], torch.tensor([0., 1., 0., 0.]))
    assert sar.grad is not None
    assert sar.grad.abs().sum() > 0
    assert rgb.grad is None
```

Add a second boundary test:

```python
def test_rgb_teacher_ignores_sar_bucket_without_rgb_anchor():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ClassScalePrototypeAligner

    aligner = ClassScalePrototypeAligner(
        in_channels=4,
        class_pairs=((0, 6), (4, 2)),
        scale_thresholds=(4.0, 8.0),
        rgb_teacher=True)
    features = dict(
        sar=(torch.randn(1, 4, 8, 8, requires_grad=True),),
        rgb=(torch.randn(1, 4, 8, 8, requires_grad=True),))
    boxes = dict(
        sar=[torch.tensor([[2., 2., 3., 3.]])],
        rgb=[torch.tensor([[3., 3., 3., 3., 0.]])])
    labels = dict(sar=[torch.tensor([4])], rgb=[torch.tensor([6])])
    metas = dict(
        sar=[dict(img_shape=(8, 8, 3))],
        rgb=[dict(img_shape=(8, 8, 3))])

    loss = aligner(features, boxes, labels, metas)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0)
```

- [ ] **Step 2: Run the test and verify the constructor failure**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py -k "rgb_teacher" -q
```

Expected: FAIL because `rgb_teacher` is not accepted.

- [ ] **Step 3: Add the asymmetric configuration field**

Extend `ClassScalePrototypeAligner.__init__`:

```python
def __init__(self, in_channels=256,
             class_pairs=((0, 6), (4, 2), (5, 12)),
             scale_thresholds=(32.0, 96.0), temperature=0.1,
             loss_weight=0.1, ema_momentum=0.99,
             min_anchor_count=1, small_pool_grid=3,
             medium_pool_edges=True, class_margin=0.05,
             rotate_sampling=False, rgb_teacher=False):
```

Store it with the other scalar settings:

```python
self.rgb_teacher = bool(rgb_teacher)
```

- [ ] **Step 4: Extract the existing classification calculation**

Add this method before `forward`:

```python
def _prototype_loss(self, vectors, targets):
    vectors = F.normalize(vectors.float(), dim=1)
    targets = targets.to(device=vectors.device, dtype=torch.long)
    active = self.prototype_counts >= self.min_anchor_count
    valid = active[targets]
    if not valid.any():
        return vectors.sum() * 0
    vectors = vectors[valid]
    targets = targets[valid]
    prototypes = F.normalize(self.prototypes.float(), dim=1)
    logits = vectors @ prototypes.transpose(0, 1) / self.temperature
    logits = logits.masked_fill(~active[None, :], -1e4)
    if self.class_margin > 0 and targets.unique().numel() > 1:
        logits = logits.clone()
        rows = torch.arange(logits.shape[0], device=logits.device)
        logits[rows, targets] -= self.class_margin
    return self.loss_weight * F.cross_entropy(logits, targets)
```

- [ ] **Step 5: Add the RGB-teacher branch before existing symmetric behavior**

Replace `forward` with:

```python
def forward(self, features, boxes, labels, metas):
    if self.rgb_teacher:
        rgb_vectors, rgb_targets = self._domain_samples(
            features['rgb'], boxes['rgb'], labels['rgb'], metas['rgb'], 'rgb')
        if rgb_vectors:
            teacher_vectors = F.normalize(
                torch.cat(rgb_vectors).detach().float(), dim=1)
            teacher_targets = torch.cat(rgb_targets).to(
                device=teacher_vectors.device, dtype=torch.long)
            self._update_prototypes(teacher_vectors, teacher_targets)

        sar_vectors, sar_targets = self._domain_samples(
            features['sar'], boxes['sar'], labels['sar'], metas['sar'], 'sar')
        if not sar_vectors:
            return self.prototypes.sum() * 0
        return self._prototype_loss(
            torch.cat(sar_vectors), torch.cat(sar_targets))

    vectors = []
    targets = []
    for domain in ('sar', 'rgb'):
        if domain not in features:
            continue
        domain_vectors, domain_targets = self._domain_samples(
            features[domain], boxes[domain], labels[domain], metas[domain],
            domain)
        vectors.extend(domain_vectors)
        targets.extend(domain_targets)
    if not vectors:
        return self.prototypes.sum() * 0
    vectors = F.normalize(torch.cat(vectors).float(), dim=1)
    targets = torch.cat(targets).to(device=vectors.device, dtype=torch.long)
    self._update_prototypes(vectors.detach(), targets)
    return self._prototype_loss(vectors, targets)
```

- [ ] **Step 6: Run asymmetric and existing prototype tests**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py -k "rgb_teacher or prototype" -q
```

Expected: all selected tests PASS.

- [ ] **Step 7: Commit asymmetric prototype behavior**

```powershell
git add mmrotate/models/detectors/dual_source_detector.py tests/test_hgd_integration.py
git commit -m "feat: add RGB-teacher prototype alignment"
```

---

### Task 3: Route prototype gradients only through the SAR adapter

**Files:**
- Modify: `tests/test_hgd_integration.py`
- Modify: `mmrotate/models/detectors/dual_source_detector.py:197-300`

- [ ] **Step 1: Write the failing gradient-isolation test**

Add to `tests/test_hgd_integration.py`:

```python
def test_prototype_feature_path_detaches_shared_features():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import (
        DualSourceDetector, ResidualFeatureAdapter)

    detector = DualSourceDetector.__new__(DualSourceDetector)
    torch.nn.Module.__init__(detector)
    detector.prototype_detach_shared = True
    detector.private_adapters = torch.nn.ModuleDict({
        'sar': torch.nn.ModuleList([ResidualFeatureAdapter(4, 2)]),
        'rgb': torch.nn.ModuleList([ResidualFeatureAdapter(4, 2)]),
    })
    sar = torch.randn(1, 4, 8, 8, requires_grad=True)
    rgb = torch.randn(1, 4, 8, 8, requires_grad=True)

    prototype_features = detector._prototype_features(
        dict(sar=(sar,), rgb=(rgb,)))
    loss = prototype_features['sar'][0].sum()
    loss.backward()

    assert sar.grad is None
    assert rgb.grad is None
    assert detector.private_adapters['sar'][0].layers[-1].weight.grad \
        is not None
    assert detector.private_adapters['rgb'][0].layers[-1].weight.grad \
        is None
```

- [ ] **Step 2: Run the test and verify the missing helper failure**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py::test_prototype_feature_path_detaches_shared_features -q
```

Expected: FAIL because `_prototype_features` is missing.

- [ ] **Step 3: Add adapter construction arguments to the detector**

Extend `DualSourceDetector.__init__` with:

```python
private_adapter_channels=0,
private_adapter_domains=('sar', 'rgb'),
```

Replace prototype-aligner construction with:

```python
align_cfg = dict(prototype_align or {})
self.prototype_detach_shared = bool(
    align_cfg.pop('detach_shared', False))
self.prototype_aligner = (ClassScalePrototypeAligner(
    **align_cfg) if prototype_align else None)

self.private_adapters = nn.ModuleDict()
if private_adapter_channels:
    if not self.with_neck or not hasattr(self.neck, 'fpn_convs'):
        raise ValueError('private adapters require an FPN neck')
    channels = int(self.neck.out_channels)
    level_count = len(self.neck.fpn_convs)
    for domain in private_adapter_domains:
        if domain not in self.train_datasets:
            raise ValueError(f'unsupported adapter domain: {domain}')
        self.private_adapters[domain] = nn.ModuleList([
            ResidualFeatureAdapter(channels, private_adapter_channels)
            for _ in range(level_count)
        ])
if self.prototype_detach_shared and 'sar' not in self.private_adapters:
    raise ValueError(
        'detach_shared requires a SAR private adapter')
```

- [ ] **Step 4: Add shared helper methods**

Add before `forward_train`:

```python
def _adapt_domain_features(self, features, domain, detach=False):
    inputs = tuple(feature.detach() if detach else feature
                   for feature in features)
    if domain not in self.private_adapters:
        return inputs
    adapters = self.private_adapters[domain]
    if len(inputs) != len(adapters):
        raise ValueError('feature and adapter level counts must match')
    return tuple(adapter(feature)
                 for adapter, feature in zip(adapters, inputs))

def _prototype_features(self, shared_features):
    return dict(
        sar=self._adapt_domain_features(
            shared_features['sar'], 'sar', self.prototype_detach_shared),
        rgb=tuple(feature.detach() for feature in shared_features['rgb'])
        if self.prototype_detach_shared else shared_features['rgb'])

def _detection_features(self, shared_features):
    return {
        domain: self._adapt_domain_features(features, domain)
        for domain, features in shared_features.items()
    }
```

- [ ] **Step 5: Split shared, prototype, and detection paths in `forward_train`**

Replace the existing feature block with:

```python
shared_features, aux = self.extract_feat(
    batch_inputs, density_inputs, domains,
    hgd_targets=target_inputs, img_metas=meta_inputs)
losses = {key: value for key, value in aux.items()
          if key.startswith('loss_')}
if (self.prototype_aligner is not None and
        all(domain in shared_features for domain in ('sar', 'rgb'))):
    losses['loss_proto_align'] = self.prototype_aligner(
        self._prototype_features(shared_features), boxes, labels, metas)
features = self._detection_features(shared_features)
```

Keep the existing SAR and RGB head code below this block unchanged.

- [ ] **Step 6: Add a detection-gradient regression test**

Add:

```python
def test_detection_feature_path_updates_shared_and_private_features():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import (
        DualSourceDetector, ResidualFeatureAdapter)

    detector = DualSourceDetector.__new__(DualSourceDetector)
    torch.nn.Module.__init__(detector)
    detector.private_adapters = torch.nn.ModuleDict({
        'sar': torch.nn.ModuleList([ResidualFeatureAdapter(4, 2)]),
    })
    shared = torch.randn(1, 4, 8, 8, requires_grad=True)

    output = detector._detection_features(dict(sar=(shared,)))['sar'][0]
    output.sum().backward()

    assert shared.grad is not None
    assert shared.grad.abs().sum() > 0
    assert detector.private_adapters['sar'][0].layers[-1].weight.grad \
        is not None
```

- [ ] **Step 7: Run the focused gradient tests**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py -k "private_feature_adapter or prototype_feature_path or detection_feature_path or rgb_teacher" -q
```

Expected: all selected tests PASS.

- [ ] **Step 8: Commit detector routing**

```powershell
git add mmrotate/models/detectors/dual_source_detector.py tests/test_hgd_integration.py
git commit -m "feat: isolate prototype gradients with private adapters"
```

---

### Task 4: Add full-data method and ablation configurations

**Files:**
- Create: `configs/SM3Det/SM3Det_hgd_convnext_t_proto05.py`
- Create: `configs/SM3Det/SM3Det_hgd_convnext_t_private_only.py`
- Create: `configs/SM3Det/SM3Det_hgd_convnext_t_asym_sar.py`
- Create: `configs/SM3Det/SM3Det_hgd_convnext_t_asym_private.py`
- Modify: `tests/test_hgd_integration.py`

- [ ] **Step 1: Write failing configuration assertions**

Add:

```python
def test_asymmetric_private_alignment_configs():
    from mmcv import Config

    config_dir = PROJECT_ROOT / 'configs' / 'SM3Det'
    control = Config.fromfile(str(
        config_dir / 'SM3Det_hgd_convnext_t_proto05.py'))
    private_only = Config.fromfile(str(
        config_dir / 'SM3Det_hgd_convnext_t_private_only.py'))
    sar_only = Config.fromfile(str(
        config_dir / 'SM3Det_hgd_convnext_t_asym_sar.py'))
    complete = Config.fromfile(str(
        config_dir / 'SM3Det_hgd_convnext_t_asym_private.py'))

    assert control.model.prototype_align.loss_weight == 0.05
    assert control.model.prototype_align.rotate_sampling is False
    assert private_only.model.prototype_align is None
    assert private_only.model.private_adapter_channels == 64
    assert tuple(private_only.model.private_adapter_domains) == ('sar', 'rgb')
    assert tuple(sar_only.model.private_adapter_domains) == ('sar',)
    assert sar_only.model.prototype_align.rgb_teacher is True
    assert sar_only.model.prototype_align.detach_shared is True
    assert tuple(complete.model.private_adapter_domains) == ('sar', 'rgb')
    assert complete.model.prototype_align.loss_weight == 0.05
    assert complete.model.prototype_align.rotate_sampling is False
    assert complete.model.prototype_align.rgb_teacher is True
    assert complete.model.prototype_align.detach_shared is True
```

- [ ] **Step 2: Run the test and verify missing-file failures**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py::test_asymmetric_private_alignment_configs -q
```

Expected: FAIL because the four configuration files do not exist.

- [ ] **Step 3: Create the weight-0.05 control**

`SM3Det_hgd_convnext_t_proto05.py`:

```python
_base_ = ['./SM3Det_hgd_convnext_t.py']

work_dir = './work_dirs/b4-v2-proto05'
model = dict(
    prototype_align=dict(
        loss_weight=0.05,
        rotate_sampling=False))
load_from = None
resume_from = None
```

- [ ] **Step 4: Create the private-adapter-only ablation**

`SM3Det_hgd_convnext_t_private_only.py`:

```python
_base_ = ['./SM3Det_hgd_convnext_t.py']

work_dir = './work_dirs/b4-v3-private-only'
model = dict(
    private_adapter_channels=64,
    private_adapter_domains=('sar', 'rgb'),
    prototype_align=None)
load_from = None
resume_from = None
```

- [ ] **Step 5: Create the SAR-adapter asymmetric ablation**

`SM3Det_hgd_convnext_t_asym_sar.py`:

```python
_base_ = ['./SM3Det_hgd_convnext_t.py']

work_dir = './work_dirs/b4-v3-asym-sar'
model = dict(
    private_adapter_channels=64,
    private_adapter_domains=('sar',),
    prototype_align=dict(
        loss_weight=0.05,
        rotate_sampling=False,
        rgb_teacher=True,
        detach_shared=True))
load_from = None
resume_from = None
```

- [ ] **Step 6: Create the complete method configuration**

`SM3Det_hgd_convnext_t_asym_private.py`:

```python
_base_ = ['./SM3Det_hgd_convnext_t.py']

work_dir = './work_dirs/b4-v3-asym-private'
model = dict(
    private_adapter_channels=64,
    private_adapter_domains=('sar', 'rgb'),
    prototype_align=dict(
        loss_weight=0.05,
        rotate_sampling=False,
        rgb_teacher=True,
        detach_shared=True))
load_from = None
resume_from = None
```

- [ ] **Step 7: Run configuration and syntax checks**

Run:

```powershell
python -m py_compile configs/SM3Det/SM3Det_hgd_convnext_t_proto05.py configs/SM3Det/SM3Det_hgd_convnext_t_private_only.py configs/SM3Det/SM3Det_hgd_convnext_t_asym_sar.py configs/SM3Det/SM3Det_hgd_convnext_t_asym_private.py
python -m pytest tests/test_hgd_integration.py::test_asymmetric_private_alignment_configs -q
```

Expected: syntax command exits `0`; pytest PASS.

- [ ] **Step 8: Commit configurations**

```powershell
git add configs/SM3Det/SM3Det_hgd_convnext_t_proto05.py configs/SM3Det/SM3Det_hgd_convnext_t_private_only.py configs/SM3Det/SM3Det_hgd_convnext_t_asym_sar.py configs/SM3Det/SM3Det_hgd_convnext_t_asym_private.py tests/test_hgd_integration.py
git commit -m "feat: add asymmetric alignment ablation configs"
```

---

### Task 5: Verify parameter budget and complete regression coverage

**Files:**
- Modify: `tests/test_hgd_integration.py`

- [ ] **Step 1: Write the parameter-budget test**

Add:

```python
def test_private_adapters_stay_below_five_percent_parameter_budget():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmcv import Config
    from mmrotate.models import build_detector

    cfg = Config.fromfile(str(
        PROJECT_ROOT / 'configs' / 'SM3Det' /
        'SM3Det_hgd_convnext_t_asym_private.py'))
    model = build_detector(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    total = sum(parameter.numel() for parameter in model.parameters())
    adapter = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith('private_adapters.'))

    assert adapter == 330880
    assert adapter / total < 0.05
```

- [ ] **Step 2: Run the budget test**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py::test_private_adapters_stay_below_five_percent_parameter_budget -q
```

Expected: PASS with adapter count `330880` and ratio below `0.05`.

- [ ] **Step 3: Run all focused HGD/prototype tests**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py -k "adapter or prototype or config" -q
```

Expected: all selected tests PASS; CUDA-only tests may be skipped when CUDA is unavailable.

- [ ] **Step 4: Run the complete integration test file**

Run:

```powershell
python -m pytest tests/test_hgd_integration.py -q
```

Expected: all runnable tests PASS with no unexpected errors.

- [ ] **Step 5: Check syntax and patch quality**

Run:

```powershell
python -m py_compile mmrotate/models/detectors/dual_source_detector.py tests/test_hgd_integration.py
git diff --check
```

Expected: both commands exit `0` with no output from `git diff --check`.

- [ ] **Step 6: Commit verification coverage**

```powershell
git add tests/test_hgd_integration.py
git commit -m "test: verify asymmetric private alignment budget"
```

---

### Task 6: Run smoke training before full-data experiments

**Files:**
- No code changes expected.

- [ ] **Step 1: Run a short complete-method smoke training**

Run on the training server:

```bash
python tools/train.py configs/SM3Det/SM3Det_hgd_convnext_t_asym_private.py --seed 0 --deterministic --cfg-options runner.max_iters=200 evaluation.interval=200 evaluation2.interval=200 checkpoint_config.interval=200 work_dir=./work_dirs/b4-v3-asym-private-smoke
```

Expected:

- training reaches iteration `200`;
- total loss remains finite;
- `loss_proto_align` is finite and non-zero when shared classes are sampled;
- a checkpoint and both modality evaluations are written.

- [ ] **Step 2: Inspect gradients and adapter learning**

Run:

```bash
python - <<'PY'
import torch

checkpoint = torch.load(
    'work_dirs/b4-v3-asym-private-smoke/iter_200.pth',
    map_location='cpu')
state = checkpoint['state_dict']
adapter_keys = [key for key in state if key.startswith('private_adapters.')]
assert adapter_keys
assert any(state[key].abs().sum().item() > 0 for key in adapter_keys)
print('adapter checkpoint check: ok')
PY
```

Expected: `adapter checkpoint check: ok`.

- [ ] **Step 3: Start the four controlled full-data runs**

Run each with the same seed and deterministic setting:

```bash
python tools/train.py configs/SM3Det/SM3Det_hgd_convnext_t_proto05.py --seed 0 --deterministic
python tools/train.py configs/SM3Det/SM3Det_hgd_convnext_t_private_only.py --seed 0 --deterministic
python tools/train.py configs/SM3Det/SM3Det_hgd_convnext_t_asym_sar.py --seed 0 --deterministic
python tools/train.py configs/SM3Det/SM3Det_hgd_convnext_t_asym_private.py --seed 0 --deterministic
```

Expected success criterion for the complete method:

- SAR bbox mAP greater than `0.5268`;
- RGB standard mAP greater than `0.4591`;
- no total-loss NaN/Inf;
- RGB non-shared-class mean does not regress while overall RGB mAP improves.

Do not average SAR COCO mAP and RGB mAP into one score; report them separately.
