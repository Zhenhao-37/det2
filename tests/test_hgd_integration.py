import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


MODULE_PATH = (Path(__file__).parents[1] / 'mmrotate' / 'models' /
               'backbones' / 'hgd_modules.py')
PROJECT_ROOT = Path(__file__).parents[1]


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
    assert cfg.model.backbone.hgd_loss_weights == dict(
        map=0.1, grid=0.5, flow=0.0)
    assert cfg.optimizer_config.type == (
        'GradientCumulativeFp16OptimizerHook')
    assert cfg.optimizer_config.cumulative_iters == 8
    assert cfg.optimizer_config.loss_scale == 'dynamic'
    assert cfg.get('fp16') is None
    assert cfg.iters_per_epoch == 35644
    assert cfg.runner.max_iters == 427728
    assert cfg.lr_config.step == [285152, 392084]
