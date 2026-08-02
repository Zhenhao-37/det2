import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


MODULE_PATH = (Path(__file__).parents[1] / 'mmrotate' / 'models' /
               'backbones' / 'hgd_modules.py')
PROJECT_ROOT = Path(__file__).parents[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_moe_noisy_gating_stays_finite_under_fp16_autocast():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.backbones.convnext_moe import MoE_layer

    layer = MoE_layer(dict(
        noisy_gating=True,
        num_experts=8,
        top_k=2,
        gating='cosine',
        in_channels=4,
        mid_channels=8,
        pw_conv=torch.nn.Linear,
        act_cfg=dict(type='GELU'),
        use_grn=False)).cuda().train()
    with torch.no_grad():
        layer.w_noise.fill_(1000.)
    features = torch.full((16, 4), 1000., device='cuda')

    with torch.cuda.amp.autocast():
        gates, load = layer.noisy_top_k_gating(features, True)

    assert torch.isfinite(gates).all()
    assert torch.isfinite(load).all()


def test_moe_noisy_gating_reports_first_nonfinite_tensor():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.backbones.convnext_moe import MoE_layer

    layer = MoE_layer(dict(
        noisy_gating=True,
        num_experts=8,
        top_k=2,
        gating='cosine',
        in_channels=4,
        mid_channels=8,
        pw_conv=torch.nn.Linear,
        act_cfg=dict(type='GELU'),
        use_grn=False)).train()
    features = torch.ones(16, 4)
    features[0, 0] = float('nan')

    with pytest.raises(
            FloatingPointError,
            match=r'MoE noisy gating.*first_nonfinite=x'):
        layer.noisy_top_k_gating(features, True)


def test_fp16_optimizer_reports_first_nonfinite_gradient():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.core.hook import FiniteGradientCumulativeFp16OptimizerHook

    model = torch.nn.Module()
    model.w_noise = torch.nn.Parameter(torch.ones(2))
    model.w_noise.grad = torch.tensor([float('nan'), float('inf')])
    hook = FiniteGradientCumulativeFp16OptimizerHook(
        cumulative_iters=8,
        loss_scale='dynamic',
        grad_clip=dict(max_norm=35, norm_type=2))
    hook.before_run(SimpleNamespace(model=model))

    with pytest.raises(
            FloatingPointError,
            match=r'w_noise.*nan=1.*posinf=1.*loss_scale='):
        hook.clip_grads(model.parameters())


def test_private_only_config_checks_gradients_before_optimizer_step():
    from mmcv import Config

    cfg = Config.fromfile(str(
        PROJECT_ROOT / 'configs' / 'SM3Det' /
        'SM3Det_hgd_convnext_t_private_only.py'))

    assert cfg.optimizer_config.type == \
        'FiniteGradientCumulativeFp16OptimizerHook'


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
    prototype_features['sar'][0].sum().backward()

    assert sar.grad is None
    assert rgb.grad is None
    assert detector.private_adapters['sar'][0].layers[-1].weight.grad is not None
    assert detector.private_adapters['rgb'][0].layers[-1].weight.grad is None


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
    assert detector.private_adapters['sar'][0].layers[-1].weight.grad is not None


def test_simple_test_uses_private_adapter():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import DualSourceDetector

    class AddOne(torch.nn.Module):

        def forward(self, feature):
            return feature + 1

    detector = DualSourceDetector.__new__(DualSourceDetector)
    torch.nn.Module.__init__(detector)
    detector.train_datasets = ('sar', 'rgb')
    detector.private_adapters = torch.nn.ModuleDict({
        'sar': torch.nn.ModuleList([AddOne()]),
    })
    feature = torch.zeros(1, 4, 8, 8)
    detector.extract_feat = lambda *args, **kwargs: ({'sar': (feature,)}, None)
    received = {}

    def simple_test(features, *args, **kwargs):
        received['features'] = features
        return [(torch.empty(0, 5), torch.empty(0, dtype=torch.long))]

    detector.sar_bbox_head = SimpleNamespace(
        num_classes=1, simple_test=simple_test)
    detector.simple_test(
        feature, [{}], feature, 'sar')

    assert torch.equal(received['features'][0], feature + 1)


def test_multitask_fpn_adapter_count_uses_output_levels():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.necks.Multitask_FPN import MultitaskFPN

    neck = MultitaskFPN(
        in_channels=[4, 4, 4, 4], out_channels=4, num_outs=5,
        extra_level=1, add_extra_convs='on_output')
    outputs = neck([
        torch.randn(1, 4, 16, 16), torch.randn(1, 4, 8, 8),
        torch.randn(1, 4, 4, 4), torch.randn(1, 4, 2, 2),
    ])

    assert len(neck.fpn_convs) == 6
    assert len(outputs) == neck.num_outs == 5


def load_hgd_modules():
    spec = importlib.util.spec_from_file_location('hgd_modules', MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_hybrid_kernel_is_nonnegative_normalized_and_radial():
    hgd = load_hgd_modules()
    sampler = hgd.OpticalGaussianDownsampler(kernel_size=65)
    assert torch.all(sampler.kernel >= 0)
    assert torch.allclose(sampler.kernel.sum(), torch.tensor(1.0))
    assert sampler.kernel.shape == (65, 65)
    assert torch.allclose(sampler.kernel, sampler.kernel.flip(0))
    assert torch.allclose(sampler.kernel, sampler.kernel.flip(1))
    assert sampler.kernel[32, 32] < sampler.kernel[32, 42]


def test_optical_downsampler_uses_fixed_output_size_and_bounds_grid():
    hgd = load_hgd_modules()
    sampler = hgd.OpticalGaussianDownsampler(
        kernel_size=15, output_size=16)
    image = torch.rand(2, 3, 32, 40, requires_grad=True)
    density = torch.ones(2, 1, 8, 10, requires_grad=True)
    sampled, grid, displacement = sampler(image, density, alpha=0.02)

    assert sampled.shape[-2:] == (16, 16)
    assert grid.shape == (2, 16, 16, 2)
    assert torch.isfinite(grid).all()
    assert grid.min() >= -1 and grid.max() <= 1
    assert displacement.shape == grid.shape
    assert displacement.abs().max() < 1e-5
    sampled.mean().backward()
    assert density.grad is not None


def test_sampler_supports_per_image_tensor_alpha():
    hgd = load_hgd_modules()
    sampler = hgd.OpticalGaussianDownsampler(
        kernel_size=15, output_size=16)
    image = torch.rand(2, 3, 32, 32)
    density = torch.full((2, 1, 8, 8), 1e-3)
    density[:, :, 1, 1] = 10
    alpha = torch.tensor([0.0, 0.02], requires_grad=True)

    sampled, _, displacement = sampler(image, density, alpha)

    assert displacement[0].abs().max() < 1e-6
    assert displacement[1].abs().max() > 0
    sampled.mean().backward()
    assert alpha.grad is not None


def test_density_confidence_drops_when_spatial_predictions_disagree():
    hgd = load_hgd_modules()
    density = torch.ones(2, 1, 8, 8)
    changed = density.clone()
    changed[1, :, :4] = 4

    confidence, consistency = hgd.density_confidence(density, changed)

    assert confidence.shape == (2, 1, 1, 1)
    assert consistency.shape == (2, 1, 1, 1)
    assert confidence[0].item() == pytest.approx(1.0)
    assert confidence[1] < confidence[0]
    assert consistency[1] > consistency[0]


def test_grid_fold_loss_detects_orientation_reversal():
    hgd = load_hgd_modules()
    identity = hgd.identity_grid(
        1, 12, 16, torch.device('cpu'), torch.float32)
    folded = identity.clone()
    folded[..., 0] = -folded[..., 0]

    assert hgd.grid_fold_loss(identity).item() == pytest.approx(0.0)
    assert hgd.grid_fold_loss(folded).item() > 0


def test_density_stem_outputs_positive_values():
    hgd = load_hgd_modules()
    stem = hgd.DensityStem(in_channels=3)
    density = stem(torch.randn(2, 3, 32, 32), output_size=(8, 8))
    assert density.shape == (2, 1, 8, 8)
    assert torch.isfinite(density).all()
    assert torch.all(density > 0)


def test_sar_sigma_increases_for_noise_but_stays_small_at_edge():
    hgd = load_hgd_modules()
    torch.manual_seed(0)
    sampler = hgd.SARAwareGaussianDownsampler(kernel_size=15)
    clean = torch.full((1, 3, 48, 48), 0.5)
    noisy = (clean + 0.18 * torch.randn_like(clean)).clamp(0, 1)
    edge = torch.zeros_like(clean)
    edge[:, :, :, 24:] = 1

    sigma_clean = sampler.compute_sigma_map(clean)
    sigma_noisy = sampler.compute_sigma_map(noisy)
    sigma_edge = sampler.compute_sigma_map(edge)

    assert sigma_noisy.mean() > sigma_clean.mean()
    edge_band = sigma_edge[:, :, :, 22:27]
    assert edge_band.mean() < sigma_noisy.mean()
    assert sigma_noisy.min() >= sampler.sigma_min
    assert sigma_noisy.max() <= sampler.sigma_max


def test_sar_prefilter_reduces_noise_variance():
    hgd = load_hgd_modules()
    torch.manual_seed(0)
    sampler = hgd.SARAwareGaussianDownsampler(kernel_size=15)
    image = (torch.full((1, 3, 48, 48), 0.5) +
             0.2 * torch.randn(1, 3, 48, 48)).clamp(0, 1)
    sigma_map = sampler.compute_sigma_map(image)
    filtered = sampler.adaptive_prefilter(image, sigma_map)
    assert filtered.var() < image.var()


def test_registration_flow_is_bounded_and_keeps_shape():
    hgd = load_hgd_modules()
    registration = hgd.LearnedFlowRegistration(16, max_flow_px=2.0)
    uniform = torch.rand(2, 16, 20, 24)
    deformed = torch.rand(2, 16, 10, 12)
    aligned, flow_px = registration(uniform, deformed)
    assert aligned.shape == uniform.shape
    assert flow_px.shape == (2, 2, 20, 24)
    assert flow_px.abs().max() <= 2.0
    assert torch.isfinite(aligned).all()


def test_paper_grid_smoothness_and_flow_regularization_are_finite():
    hgd = load_hgd_modules()
    grid = hgd.identity_grid(1, 12, 16, torch.device('cpu'), torch.float32)
    flow = torch.zeros(1, 2, 12, 16)
    assert hgd.grid_smoothness(grid).item() > 0
    assert hgd.flow_regularization(flow).item() == 0


def test_density_targets_use_paper_scale_sigmas_and_box_masks():
    hgd = load_hgd_modules()
    targets = hgd.build_density_targets(
        [torch.tensor([[120., 120., 136., 136.]]),
         torch.tensor([[96., 96., 160., 160.]]),
         torch.tensor([[64., 64., 192., 192.]]),
         torch.empty(0, 4)],
        output_size=(256, 256), image_size=(256, 256))
    assert targets.shape == (4, 1, 256, 256)
    assert torch.all(targets[:3, 0, 128, 128] == 1)
    assert targets[0, 0, 128, 132] < targets[1, 0, 128, 132]
    assert targets[1, 0, 128, 132] < targets[2, 0, 128, 132]
    assert targets[0, 0, 128, 119] == 0
    assert targets[3].sum() == 0


def test_density_targets_apply_rotated_obb_mask():
    hgd = load_hgd_modules()
    targets = hgd.build_density_targets(
        [torch.tensor([[128., 128., 80., 20., torch.pi / 4]])],
        output_size=(256, 256), image_size=(256, 256))
    assert targets[0, 0, 150, 150] > 0
    assert targets[0, 0, 128, 150] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_downsamplers_are_finite_in_cuda_fp16():
    hgd = load_hgd_modules()
    image = torch.rand(1, 3, 64, 64, device='cuda', dtype=torch.float16)
    density = torch.rand(1, 1, 16, 16, device='cuda', dtype=torch.float16)
    optical = hgd.OpticalGaussianDownsampler(
        kernel_size=15, output_size=32).cuda().half()
    sar = hgd.SARAwareGaussianDownsampler(
        kernel_size=15, output_size=32).cuda().half()
    optical_output = optical(image, density, alpha=0.02)[0]
    sar_output = sar(image, density, alpha=0.01,
                     statistics_image=image)[0]
    assert torch.isfinite(optical_output).all()
    assert torch.isfinite(sar_output).all()


def test_hgd_backbone_returns_four_features_and_aux_dict():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.backbones.hgd_convnext import HGDConvNeXtMultiInput

    model = HGDConvNeXtMultiInput(
        arch=dict(depths=[1, 1, 1, 1], channels=[8, 16, 32, 64]),
        out_indices=[0, 1, 2, 3],
        MoE_Block_inds=[[], [], [], []],
        hgd_enabled=True,
        density_size=16,
        deform_output_size=32,
        init_cfg=None)
    inputs = [torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)]
    density_inputs = [torch.rand(1, 3, 64, 64),
                      torch.rand(1, 3, 64, 64)]
    targets = [[torch.empty(0, 4)], [torch.empty(0, 5)]]
    features, aux = model(
        inputs, ['sar', 'rgb'], density_inputs=density_inputs,
        hgd_targets=targets, img_metas=[[{}], [{}]])
    assert [feature.shape[1] for feature in features] == [8, 16, 32, 64]
    assert [feature.shape[0] for feature in features] == [2, 2, 2, 2]
    assert isinstance(aux, dict)
    assert 'loss_hgd_grid_sar' in aux
    assert 'loss_hgd_grid_rgb' in aux
    assert 'loss_hgd_consistency_sar' in aux
    assert 'loss_hgd_consistency_rgb' in aux
    assert 'loss_hgd_fold_sar' in aux
    assert 'loss_hgd_fold_rgb' in aux
    assert 0 <= aux['hgd_alpha_sar'] <= 0.02
    assert 0 <= aux['hgd_alpha_rgb'] <= 0.02


def test_hgd_backbone_hard_bypass_keeps_uniform_contract():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.backbones.hgd_convnext import HGDConvNeXtMultiInput

    model = HGDConvNeXtMultiInput(
        arch=dict(depths=[1, 1, 1, 1], channels=[8, 16, 32, 64]),
        out_indices=[0, 1, 2, 3],
        MoE_Block_inds=[[], [], [], []],
        hgd_enabled=False,
        init_cfg=None)
    features, aux = model([torch.rand(1, 3, 64, 64)], ['rgb'])
    assert len(features) == 4
    assert aux == {}


def test_build_density_input_preserves_rgb_bgr_values():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.datasets.pipelines.transforms import BuildDensityInput

    image = np.array([[[0, 64, 255], [32, 128, 200]]], dtype=np.uint8)
    results = BuildDensityInput('rgb')(dict(img=image.copy()))
    density = results['density_img']
    assert density.dtype == np.float32
    assert np.allclose(density, image.astype(np.float32) / 255)
    assert density.min() >= 0 and density.max() <= 1


def test_build_density_input_creates_finite_sar_channels():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.datasets.pipelines.transforms import BuildDensityInput

    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:, 8:] = 255
    density = BuildDensityInput('sar')(dict(img=image))['density_img']
    assert density.shape == (16, 16, 3)
    assert density.dtype == np.float32
    assert np.isfinite(density).all()
    assert density[..., 0].min() >= 0 and density[..., 0].max() <= 1


def test_pad_and_format_density_input_matches_pad_shape():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.datasets.pipelines.transforms import PadAndFormatDensityInput

    results = dict(
        density_img=np.ones((5, 6, 3), dtype=np.float32),
        pad_shape=(8, 9, 3))
    output = PadAndFormatDensityInput()(results)['density_img']
    assert output.stack
    assert tuple(output.data.shape) == (3, 8, 9)


def test_dual_source_gather_ignores_infrared_without_device_copy():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import DualSourceDetector

    detector = DualSourceDetector.__new__(DualSourceDetector)
    torch.nn.Module.__init__(detector)
    detector.train_datasets = ('sar', 'rgb')
    infrared = torch.ones(3, 8, 8, requires_grad=True)
    gathered = detector._gather_branches([
        dict(sar=torch.zeros(3, 8, 8), rgb=None, ifr=infrared),
        dict(sar=None, rgb=torch.zeros(3, 8, 8), ifr=infrared),
    ], stack=True)
    assert set(gathered) == {'sar', 'rgb'}
    assert gathered['sar'].shape == (1, 3, 8, 8)
    assert gathered['rgb'].shape == (1, 3, 8, 8)
    assert infrared.grad is None


def test_class_scale_prototype_alignment_is_shared_and_differentiable():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ClassScalePrototypeAligner

    sar_features = tuple(
        torch.randn(1, 8, size, size, requires_grad=True)
        for size in (16, 8, 4))
    rgb_features = tuple(
        torch.randn(1, 8, size, size, requires_grad=True)
        for size in (16, 8, 4))
    aligner = ClassScalePrototypeAligner(
        in_channels=8,
        class_pairs=((0, 6), (4, 2), (5, 12)),
        scale_thresholds=(16.0, 32.0),
        temperature=0.1,
        loss_weight=0.1)
    features = dict(sar=sar_features, rgb=rgb_features)
    boxes = dict(
        sar=[torch.tensor([[4., 4., 12., 12.],
                           [8., 8., 56., 56.]])],
        rgb=[torch.tensor([[8., 8., 8., 8., 0.],
                           [32., 32., 40., 40., 0.]])])
    labels = dict(
        sar=[torch.tensor([0, 5])],
        rgb=[torch.tensor([6, 12])])
    metas = dict(
        sar=[dict(img_shape=(64, 64, 3))],
        rgb=[dict(img_shape=(64, 64, 3))])

    loss = aligner(features, boxes, labels, metas)

    assert torch.isfinite(loss)
    assert loss.item() > 0
    loss.backward()
    assert aligner.prototypes.grad is None
    assert sar_features[0].grad is not None
    assert rgb_features[0].grad is not None


def test_prototype_anchors_use_ema_buffers_not_trainable_parameters():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ClassScalePrototypeAligner

    aligner = ClassScalePrototypeAligner(
        in_channels=4, class_pairs=((0, 6),), ema_momentum=0.5)
    assert 'prototypes' not in dict(aligner.named_parameters())
    assert 'prototypes' in dict(aligner.named_buffers())
    sar_features = (torch.ones(1, 4, 8, 8, requires_grad=True),)
    rgb_features = (torch.full((1, 4, 8, 8), 2., requires_grad=True),)
    features = dict(sar=sar_features, rgb=rgb_features)
    boxes = dict(
        sar=[torch.tensor([[1., 1., 4., 4.]])],
        rgb=[torch.tensor([[2., 2., 3., 3., 0.]])])
    labels = dict(sar=[torch.tensor([0])], rgb=[torch.tensor([6])])
    metas = dict(
        sar=[dict(img_shape=(8, 8, 3))],
        rgb=[dict(img_shape=(8, 8, 3))])
    before = aligner.prototypes.clone()
    loss = aligner(features, boxes, labels, metas)
    loss.backward()
    assert torch.isfinite(loss)
    assert not torch.equal(before, aligner.prototypes)
    assert aligner.prototypes.grad is None
    assert sar_features[0].grad is not None
    assert rgb_features[0].grad is not None


def test_scale_aware_sampling_points_cover_small_and_medium_objects():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ClassScalePrototypeAligner

    aligner = ClassScalePrototypeAligner(in_channels=4, class_pairs=((0, 6),))
    centers = torch.tensor([[16., 16.]])
    widths = torch.tensor([8.])
    heights = torch.tensor([4.])
    small = aligner._sampling_points(
        centers, widths, heights, scale=0, image_w=32, image_h=32)
    medium = aligner._sampling_points(
        centers, widths, heights, scale=1, image_w=32, image_h=32)
    large = aligner._sampling_points(
        centers, widths, heights, scale=2, image_w=32, image_h=32)
    assert small.shape == (1, 9, 2)
    assert medium.shape == (1, 5, 2)
    assert large.shape == (1, 1, 2)
    assert torch.all(small >= -1) and torch.all(small <= 1)


def test_class_scale_prototype_alignment_ignores_unmatched_classes():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ClassScalePrototypeAligner

    aligner = ClassScalePrototypeAligner(
        in_channels=4,
        class_pairs=((0, 6), (4, 2), (5, 12)))
    features = dict(
        sar=(torch.randn(1, 4, 8, 8),),
        rgb=(torch.randn(1, 4, 8, 8),))
    boxes = dict(
        sar=[torch.tensor([[1., 1., 4., 4.]])],
        rgb=[torch.tensor([[2., 2., 3., 3., 0.]])])
    labels = dict(sar=[torch.tensor([1])], rgb=[torch.tensor([0])])
    metas = dict(
        sar=[dict(img_shape=(8, 8, 3))],
        rgb=[dict(img_shape=(8, 8, 3))])

    loss = aligner(features, boxes, labels, metas)

    assert loss.item() == pytest.approx(0.0)


def test_class_scale_prototype_alignment_matches_feature_dtype():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models.detectors.dual_source_detector import \
        ClassScalePrototypeAligner

    aligner = ClassScalePrototypeAligner(
        in_channels=4, class_pairs=((0, 6),))
    features = dict(
        sar=(torch.randn(1, 4, 8, 8, dtype=torch.float64),))
    boxes = dict(sar=[torch.tensor([[1., 1., 4., 4.]])])
    labels = dict(sar=[torch.tensor([0])])
    metas = dict(sar=[dict(img_shape=(8, 8, 3))])

    loss = aligner(features, boxes, labels, metas)

    assert torch.isfinite(loss)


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


def test_single_gpu_moe_training_config():
    from mmcv import Config

    cfg = Config.fromfile(str(
        PROJECT_ROOT / 'configs' / 'SM3Det' /
        'SM3Det_hgd_convnext_t.py'))
    assert cfg.model.backbone.MoE_Block_inds == [
        [], [], [0, 2, 4, 6, 8], [0, 2]]
    assert cfg.model.backbone.alpha_sar == 0.02
    assert cfg.model.backbone.alpha_rgb == 0.02
    assert cfg.model.backbone.density_size == 256
    assert cfg.model.backbone.deform_output_size == 512
    assert tuple(cfg.model.backbone.target_sigmas) == (20.0, 40.0, 60.0)
    assert tuple(cfg.model.backbone.target_thresholds) == (32.0, 96.0)
    assert cfg.model.backbone.adaptive_alpha is True
    assert cfg.model.backbone.consistency_blur_kernel == 3
    assert cfg.model.backbone.fold_margin == 0.0
    assert cfg.model.backbone.hgd_loss_weights == dict(
        map=0.1, grid=0.5, flow=0.0, consistency=0.05, fold=0.1)
    assert [tuple(pair) for pair in cfg.model.prototype_align.class_pairs] == [
        (0, 6), (4, 2), (5, 12)]
    assert tuple(cfg.model.prototype_align.scale_thresholds) == (32.0, 96.0)
    assert cfg.model.prototype_align.temperature == 0.1
    assert cfg.model.prototype_align.loss_weight == 0.1
    assert cfg.model.prototype_align.ema_momentum == 0.99
    assert cfg.model.prototype_align.min_anchor_count == 1
    assert cfg.model.prototype_align.small_pool_grid == 3
    assert cfg.model.prototype_align.medium_pool_edges is True
    assert cfg.model.prototype_align.class_margin == 0.05
    assert cfg.optimizer_config.type == (
        'GradientCumulativeFp16OptimizerHook')
    assert cfg.optimizer_config.cumulative_iters == 8
    assert cfg.optimizer_config.loss_scale == 'dynamic'
    assert cfg.get('fp16') is None
    assert cfg.iters_per_epoch == 35644
    assert cfg.runner.max_iters == 427728
    assert cfg.lr_config.step == [285152, 392084]


def test_hgd_config_restores_dynamic_submodule_optimization():
    from mmcv import Config

    cfg = Config.fromfile(str(
        PROJECT_ROOT / 'configs' / 'SM3Det' /
        'SM3Det_hgd_convnext_t.py'))
    assert cfg.lr_config.policy == 'dynamic'
    assert cfg.lr_config.min_lr == 1e-6
    assert cfg.lr_config.extra_args == dict(
        T=5, b=0.4, ema=0.01,
        backbone_policy='sigmoid_kl', head_policy='normal')
    assert cfg.lr_config.reweight_losses == dict(
        sar_loss_cls='sar_bbox_head', sar_loss_bbox='sar_bbox_head',
        sar_loss_dfl='sar_bbox_head',
        rgb_loss_rpn_cls='rgb_rpn_head',
        rgb_loss_rpn_bbox='rgb_rpn_head',
        rgb_loss_cls='rgb_roi_head', rgb_loss_bbox='rgb_roi_head')
    assert cfg.lr_config.warmup_iters == 2000


def test_dynamic_lr_keeps_zero_auxiliary_losses_finite():
    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.core.hook.dynamic_lr import DynamicLrUpdaterHook

    hook = DynamicLrUpdaterHook(
        step=[1],
        extra_args=dict(
            T=3, b=0.4, ema=0.001,
            backbone_policy='sigmoid_kl', head_policy='normal'),
        reweight_losses={
            'loss_active': 'backbone',
            'loss_zero': 'backbone'},
        warmup_iters=0)
    hook.base_lr = [1.0]
    hook.param_groups_param_names_mapping = {0: 'backbone.weight'}
    runner = SimpleNamespace(
        iter=1, epoch=0,
        outputs={'log_vars': {'loss_active': 1.0, 'loss_zero': 0.0}})

    learning_rates = hook.get_dynamic_lr(runner)

    assert len(learning_rates) == 1
    assert torch.isfinite(torch.tensor(learning_rates)).all()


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

    for cfg, work_dir in (
            (control, './work_dirs/b4-v2-proto05'),
            (private_only, './work_dirs/b4-v3-private-only'),
            (sar_only, './work_dirs/b4-v3-asym-sar'),
            (complete, './work_dirs/b4-v3-asym-private')):
        assert "_base_ = ['./SM3Det_hgd_convnext_t.py']" in cfg.text
        assert cfg.work_dir == work_dir
        assert cfg.load_from is None
        assert cfg.resume_from is None

    assert control.model.prototype_align.loss_weight == 0.05
    assert control.model.prototype_align.rotate_sampling is False
    assert private_only.model.prototype_align is None
    assert private_only.model.private_adapter_channels == 64
    assert tuple(private_only.model.private_adapter_domains) == ('sar', 'rgb')
    assert sar_only.model.private_adapter_channels == 64
    assert tuple(sar_only.model.private_adapter_domains) == ('sar',)
    assert sar_only.model.prototype_align.loss_weight == 0.05
    assert sar_only.model.prototype_align.rotate_sampling is False
    assert sar_only.model.prototype_align.rgb_teacher is True
    assert sar_only.model.prototype_align.detach_shared is True
    assert complete.model.private_adapter_channels == 64
    assert tuple(complete.model.private_adapter_domains) == ('sar', 'rgb')
    assert complete.model.prototype_align.loss_weight == 0.05
    assert complete.model.prototype_align.rotate_sampling is False
    assert complete.model.prototype_align.rgb_teacher is True
    assert complete.model.prototype_align.detach_shared is True


def test_private_adapters_stay_below_five_percent_parameter_budget():
    from mmcv import Config

    sys.path.insert(0, str(PROJECT_ROOT))
    from mmrotate.models import build_detector

    cfg = Config.fromfile(str(
        PROJECT_ROOT / 'configs' / 'SM3Det' /
        'SM3Det_hgd_convnext_t_asym_private.py'))
    detector = build_detector(cfg.model)
    total_parameters = sum(parameter.numel()
                           for parameter in detector.parameters())
    adapter_parameters = sum(
        parameter.numel() for name, parameter in detector.named_parameters()
        if name.startswith('private_adapters.'))

    assert adapter_parameters == 330880
    assert adapter_parameters / total_parameters < 0.05
