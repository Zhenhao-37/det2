import torch
import torch.nn as nn
import torch.nn.functional as F


def _odd(value):
    value = max(3, int(round(value)))
    return value if value % 2 else value + 1


def _gaussian_1d(sigma, kernel_size, device=None, dtype=torch.float32):
    radius = kernel_size // 2
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(x * x) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def gaussian_kernel_2d(sigma, kernel_size, device=None,
                       dtype=torch.float32):
    kernel_1d = _gaussian_1d(sigma, kernel_size, device, dtype)
    kernel = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel / kernel.sum()


def hybrid_gaussian_kernel_2d(kernel_size=65, sigma_wide=100.0,
                              sigma_narrow=20.0, narrow_weight=-0.2,
                              device=None, dtype=torch.float32):
    radius = kernel_size // 2
    y = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    distance = xx.square() + yy.square()
    wide = torch.exp(-distance / (2 * sigma_wide * sigma_wide))
    narrow = torch.exp(-distance / (2 * sigma_narrow * sigma_narrow))
    kernel = wide + narrow_weight * narrow
    return kernel / kernel.sum()


def identity_grid(batch_size, height, width, device, dtype):
    y = (torch.zeros(1, device=device, dtype=dtype) if height == 1 else
         torch.linspace(-1, 1, height, device=device, dtype=dtype))
    x = (torch.zeros(1, device=device, dtype=dtype) if width == 1 else
         torch.linspace(-1, 1, width, device=device, dtype=dtype))
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(
        batch_size, -1, -1, -1)


def _spatial_gradient_loss(field):
    loss = field.new_zeros(())
    if field.shape[-2] > 1:
        loss = loss + (field[..., 1:, :] - field[..., :-1, :]).pow(2).mean()
    if field.shape[-1] > 1:
        loss = loss + (field[..., 1:] - field[..., :-1]).pow(2).mean()
    return loss


def grid_smoothness(grid):
    return _spatial_gradient_loss(grid.permute(0, 3, 1, 2))


def grid_fold_loss(grid, margin=0.0):
    dx = grid[:, :-1, 1:] - grid[:, :-1, :-1]
    dy = grid[:, 1:, :-1] - grid[:, :-1, :-1]
    determinant = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    return F.relu(float(margin) - determinant).mean()


def density_confidence(density, perturbed_density, eps=1e-6):
    dims = (1, 2, 3)
    density = density / density.mean(dims, keepdim=True).clamp_min(eps)
    perturbed_density = perturbed_density / perturbed_density.mean(
        dims, keepdim=True).clamp_min(eps)
    consistency = (density - perturbed_density).abs().mean(
        dims, keepdim=True)
    return torch.exp(-consistency), consistency


def flow_regularization(flow_px):
    return flow_px.pow(2).mean() + _spatial_gradient_loss(flow_px)


def _norm_groups(channels):
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class DensityStem(nn.Module):

    def __init__(self, in_channels=3, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, 16, 5, padding=2),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, image, output_size):
        image = F.interpolate(
            image.float(), size=output_size, mode='bilinear',
            align_corners=False)
        return F.softplus(self.layers(image)) + self.eps


class _CoordinateGridSampler(nn.Module):

    def __init__(self, output_size=512, eps=1e-6):
        super().__init__()
        self.output_size = int(output_size)
        self.eps = eps

    def _grid_from_density(self, density, kernel, output_size, alpha):
        n, _, h, w = density.shape
        pad = kernel.shape[-1] // 2
        density_pad = F.pad(density, (pad, pad, pad, pad), mode='replicate')

        y = torch.arange(-pad, h + pad, device=density.device,
                         dtype=density.dtype) / max(h - 1, 1)
        x = torch.arange(-pad, w + pad, device=density.device,
                         dtype=density.dtype) / max(w - 1, 1)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        coordinates = torch.cat((xx[None, None], yy[None, None]), dim=1)
        weighted = torch.cat((density_pad,
                              density_pad * coordinates[:, :1],
                              density_pad * coordinates[:, 1:]), dim=1)
        weight = kernel.to(device=density.device, dtype=density.dtype)
        weight = weight[None, None].expand(3, 1, -1, -1)
        moments = F.conv2d(weighted, weight, groups=3)
        denominator = moments[:, :1].clamp_min(self.eps)
        density_grid = torch.cat((moments[:, 1:2] / denominator,
                                  moments[:, 2:3] / denominator), dim=1)
        density_grid = density_grid.mul(2).sub(1)
        density_grid = F.interpolate(
            density_grid, size=output_size, mode='bilinear',
            align_corners=True).permute(0, 2, 3, 1)

        base_grid = identity_grid(n, output_size[0], output_size[1],
                                  density.device, density.dtype)
        alpha = torch.as_tensor(alpha, device=density.device,
                                dtype=density.dtype)
        if alpha.numel() not in (1, n):
            raise ValueError('alpha must be scalar or have one value per image')
        alpha = alpha.reshape(-1, 1, 1, 1)
        grid = ((1 - alpha) * base_grid + alpha * density_grid).clamp(-1, 1)
        return grid, grid - base_grid

    def _sample(self, image, density, kernel, alpha):
        out_h = out_w = self.output_size
        grid, displacement = self._grid_from_density(
            density, kernel, (out_h, out_w), alpha)
        sampled = F.grid_sample(
            image, grid.to(dtype=image.dtype), mode='bilinear',
            padding_mode='border', align_corners=True)
        return sampled, grid, displacement


class OpticalGaussianDownsampler(_CoordinateGridSampler):

    def __init__(self, kernel_size=65, sigma_wide=100.0,
                 sigma_narrow=20.0, narrow_weight=-0.2,
                 output_size=512, eps=1e-6):
        super().__init__(output_size, eps)
        kernel = hybrid_gaussian_kernel_2d(
            kernel_size, sigma_wide, sigma_narrow, narrow_weight)
        self.register_buffer('kernel', kernel)

    def forward(self, image, density, alpha):
        return self._sample(image, density, self.kernel, alpha)


class SARAwareGaussianDownsampler(_CoordinateGridSampler):

    def __init__(self, kernel_size=65, sigma_wide=100.0,
                 sigma_narrow=20.0, narrow_weight=-0.2,
                 sigma_values=(0.5, 1.25, 2.0), local_window=7,
                 enl_reference=4.0, edge_threshold=0.1,
                 output_size=512, eps=1e-6):
        super().__init__(output_size, eps)
        self.sigma_min = float(sigma_values[0])
        self.sigma_max = float(sigma_values[-1])
        self.local_window = local_window
        self.enl_reference = enl_reference
        self.edge_threshold = edge_threshold

        grid_kernel = hybrid_gaussian_kernel_2d(
            kernel_size, sigma_wide, sigma_narrow, narrow_weight)
        self.register_buffer('kernel', grid_kernel)

        bank_size = _odd(6 * self.sigma_max + 1)
        bank = torch.stack([
            _gaussian_1d(float(sigma), bank_size)
            for sigma in sigma_values
        ])
        self.register_buffer('sigma_values', torch.tensor(sigma_values))
        self.register_buffer('gaussian_bank_1d', bank)
        sobel = torch.tensor([[[-1., 0., 1.], [-2., 0., 2.],
                               [-1., 0., 1.]],
                              [[-1., -2., -1.], [0., 0., 0.],
                               [1., 2., 1.]]]) / 8
        self.register_buffer('sobel', sobel[:, None])

    @staticmethod
    def _gray(image):
        return image[:, :1] if image.shape[1] == 1 else image.mean(1, keepdim=True)

    @staticmethod
    def _mean_filter(image, window):
        pad = window // 2
        return F.avg_pool2d(F.pad(image, (pad, pad, pad, pad),
                                  mode='reflect'), window, stride=1)

    def compute_sigma_map(self, statistics_image):
        gray = self._gray(statistics_image.float()).clamp(0, 1)
        mean = self._mean_filter(gray, self.local_window)
        second = self._mean_filter(gray.square(), self.local_window)
        variance = (second - mean.square()).clamp_min(0)
        noise = (self.enl_reference * variance /
                 (mean.square() + self.enl_reference * variance + self.eps))

        smooth = self._mean_filter(gray, 3)
        gradient = F.conv2d(F.pad(smooth, (1, 1, 1, 1), mode='reflect'),
                            self.sobel.to(dtype=smooth.dtype))
        gx, gy = gradient[:, :1], gradient[:, 1:]
        jxx = self._mean_filter(gx.square(), self.local_window)
        jyy = self._mean_filter(gy.square(), self.local_window)
        jxy = self._mean_filter(gx * gy, self.local_window)
        energy = jxx + jyy
        coherence = torch.sqrt((jxx - jyy).square() + 4 * jxy.square() +
                               self.eps) / (energy + self.eps)
        magnitude = torch.sqrt(energy + self.eps)
        edge = coherence.clamp(0, 1) * magnitude / (
            magnitude + self.edge_threshold * (mean + self.eps))
        edge = 1 - (1 - edge).square()
        strength = noise * (1 - edge)
        return self.sigma_min + (self.sigma_max - self.sigma_min) * strength

    def _sigma_weights(self, sigma_map):
        values = self.sigma_values.to(device=sigma_map.device,
                                      dtype=sigma_map.dtype)
        spacing = (values[1] - values[0]).clamp_min(self.eps)
        weights = (1 - (sigma_map - values.view(1, -1, 1, 1)).abs() /
                   spacing).clamp_min(0)
        return weights / weights.sum(1, keepdim=True).clamp_min(self.eps)

    def adaptive_prefilter(self, image, sigma_map):
        n, channels, h, w = image.shape
        bank = self.gaussian_bank_1d.to(device=image.device, dtype=image.dtype)
        count, size = bank.shape
        radius = size // 2

        horizontal = bank[:, None, None, :].repeat(channels, 1, 1, 1)
        filtered = F.conv2d(
            F.pad(image, (radius, radius, 0, 0), mode='reflect'),
            horizontal, groups=channels)
        vertical = bank[:, None, :, None].repeat(channels, 1, 1, 1)
        filtered = F.conv2d(
            F.pad(filtered, (0, 0, radius, radius), mode='reflect'),
            vertical, groups=channels * count)
        filtered = filtered.view(n, channels, count, h, w)
        weights = self._sigma_weights(sigma_map).unsqueeze(1)
        return (filtered * weights).sum(2)

    def forward(self, image, density, alpha, statistics_image=None):
        if statistics_image is None:
            statistics_image = image
        sigma_map = self.compute_sigma_map(statistics_image)
        sigma_map = F.interpolate(sigma_map, size=image.shape[-2:],
                                  mode='bilinear', align_corners=False)
        filtered = self.adaptive_prefilter(image, sigma_map)
        sampled, grid, displacement = self._sample(
            filtered, density, self.kernel, alpha)
        return sampled, grid, displacement, sigma_map


class LearnedFlowRegistration(nn.Module):

    def __init__(self, channels, max_flow_px=2.0):
        super().__init__()
        hidden = max(8, channels // 4)
        groups = _norm_groups(hidden)
        self.max_flow_px = max_flow_px
        self.uniform_proj = nn.Conv2d(channels, channels, 3, padding=1)
        self.deformed_proj = nn.Conv2d(channels, channels, 3, padding=1)
        self.flow_head = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 3, padding=1),
            nn.GroupNorm(groups, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 3, padding=1),
        )

    def forward(self, uniform, deformed):
        deformed = F.interpolate(deformed, size=uniform.shape[-2:],
                                 mode='bilinear', align_corners=False)
        features = torch.cat((self.uniform_proj(uniform),
                              self.deformed_proj(deformed)), dim=1)
        flow_px = self.max_flow_px * torch.tanh(self.flow_head(features))
        h, w = uniform.shape[-2:]
        flow_norm = torch.stack((2 * flow_px[:, 0] / max(w - 1, 1),
                                 2 * flow_px[:, 1] / max(h - 1, 1)), dim=-1)
        base = identity_grid(uniform.shape[0], h, w, uniform.device,
                             uniform.dtype)
        grid = (base + flow_norm.to(dtype=uniform.dtype)).clamp(-1, 1)
        aligned = F.grid_sample(deformed, grid, mode='bilinear',
                                padding_mode='border', align_corners=True)
        return aligned, flow_px


class FeatureInteractionFusion(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.local_attention = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.GroupNorm(_norm_groups(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.GroupNorm(_norm_groups(channels), channels),
        )
        self.global_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, uniform, aligned):
        weight = torch.sigmoid(self.local_attention(uniform + aligned) +
                               self.global_attention(uniform + aligned))
        return aligned * weight + uniform * (1 - weight)


def build_density_targets(gt_boxes, output_size, image_size,
                          sigmas=(20.0, 40.0, 60.0),
                          thresholds=(32.0, 96.0), device=None,
                          dtype=torch.float32):
    height, width = output_size
    image_height, image_width = image_size
    y = torch.arange(height, device=device, dtype=dtype)
    x = torch.arange(width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    targets = []
    for boxes in gt_boxes:
        boxes = boxes.to(device=device, dtype=dtype)
        target = torch.zeros(1, height, width, device=device, dtype=dtype)
        if boxes.numel() == 0:
            targets.append(target)
            continue
        if boxes.shape[-1] == 4:
            centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
            sizes = boxes[:, 2:4] - boxes[:, :2]
            angles = boxes.new_zeros(boxes.shape[0])
        else:
            centers, sizes, angles = boxes[:, :2], boxes[:, 2:4], boxes[:, 4]

        areas = sizes[:, 0] * sizes[:, 1]
        sigma_values = boxes.new_tensor(sigmas)
        box_sigmas = torch.where(
            areas <= thresholds[0] ** 2, sigma_values[0],
            torch.where(areas <= thresholds[1] ** 2,
                        sigma_values[1], sigma_values[2]))
        centers = centers * centers.new_tensor(
            [width / max(image_width, 1), height / max(image_height, 1)])
        sizes = sizes * sizes.new_tensor(
            [width / max(image_width, 1), height / max(image_height, 1)])

        for start in range(0, boxes.shape[0], 32):
            center = centers[start:start + 32]
            size = sizes[start:start + 32]
            angle = angles[start:start + 32]
            sigma = box_sigmas[start:start + 32]
            dx = xx[None] - center[:, 0, None, None]
            dy = yy[None] - center[:, 1, None, None]
            cosine = torch.cos(angle)[:, None, None]
            sine = torch.sin(angle)[:, None, None]
            local_x = cosine * dx + sine * dy
            local_y = -sine * dx + cosine * dy
            mask = ((local_x.abs() <= size[:, 0, None, None] / 2) &
                    (local_y.abs() <= size[:, 1, None, None] / 2))
            gaussian = torch.exp(
                -(dx.square() + dy.square()) /
                (2 * sigma[:, None, None].square()))
            target += (gaussian * mask).sum(0, keepdim=True)
        targets.append(target)
    return torch.stack(targets)


class HGDStage0(nn.Module):

    def __init__(self, channels, alpha_sar=0.02, alpha_rgb=0.02,
                 density_size=256, deform_output_size=512,
                 max_flow_px=2.0, target_sigmas=(20.0, 40.0, 60.0),
                 target_thresholds=(32.0, 96.0), adaptive_alpha=True,
                 consistency_blur_kernel=3, fold_margin=0.0,
                 loss_weights=None):
        super().__init__()
        self.alpha = {'sar': alpha_sar, 'rgb': alpha_rgb}
        self.density_size = int(density_size)
        self.target_sigmas = tuple(target_sigmas)
        self.target_thresholds = tuple(target_thresholds)
        self.adaptive_alpha = bool(adaptive_alpha)
        self.consistency_blur_kernel = int(consistency_blur_kernel)
        if self.consistency_blur_kernel < 1 or self.consistency_blur_kernel % 2 == 0:
            raise ValueError('consistency_blur_kernel must be a positive odd number')
        self.fold_margin = float(fold_margin)
        self.loss_weights = dict(
            map=0.1, grid=0.5, flow=0.0, consistency=0.05, fold=0.1)
        if loss_weights:
            self.loss_weights.update(loss_weights)
        self.density_stems = nn.ModuleDict({
            'sar': DensityStem(3),
            'rgb': DensityStem(3),
        })
        self.samplers = nn.ModuleDict({
            'sar': SARAwareGaussianDownsampler(
                output_size=deform_output_size),
            'rgb': OpticalGaussianDownsampler(
                output_size=deform_output_size),
        })
        self.registrations = nn.ModuleDict({
            name: LearnedFlowRegistration(channels, max_flow_px)
            for name in ('sar', 'rgb')
        })
        self.fusions = nn.ModuleDict({
            name: FeatureInteractionFusion(channels)
            for name in ('sar', 'rgb')
        })

    def forward(self, image, density_input, modality, shared_stage0,
                targets=None):
        if modality not in self.alpha:
            raise ValueError(f'Unsupported HGD modality: {modality}')
        alpha = self.alpha[modality]
        uniform = shared_stage0(image)
        if alpha == 0:
            return uniform, {}

        density_size = (self.density_size, self.density_size)
        density = self.density_stems[modality](density_input, density_size)
        consistency = density.new_zeros((density.shape[0], 1, 1, 1))
        sample_alpha = alpha
        if self.adaptive_alpha:
            radius = self.consistency_blur_kernel // 2
            blurred_input = F.avg_pool2d(
                F.pad(density_input.float(), (radius,) * 4, mode='reflect'),
                self.consistency_blur_kernel, stride=1)
            perturbed_density = self.density_stems[modality](
                blurred_input, density_size)
            confidence, consistency = density_confidence(
                density, perturbed_density)
            sample_alpha = float(alpha) * confidence
        if modality == 'sar':
            deformed_image, grid, _, _ = self.samplers[modality](
                image, density, sample_alpha,
                statistics_image=density_input[:, :1])
        else:
            deformed_image, grid, _ = self.samplers[modality](
                image, density, sample_alpha)

        deformed = shared_stage0(deformed_image)
        aligned, flow_px = self.registrations[modality](uniform, deformed)
        fused = self.fusions[modality](uniform, aligned)

        flow_loss = (flow_regularization(flow_px)
                     if self.loss_weights['flow'] else flow_px.new_zeros(()))
        aux = {
            f'loss_hgd_grid_{modality}': self.loss_weights['grid'] *
            grid_smoothness(grid),
            f'loss_hgd_flow_{modality}': self.loss_weights['flow'] *
            flow_loss,
            f'loss_hgd_consistency_{modality}':
            self.loss_weights['consistency'] * consistency.mean(),
            f'loss_hgd_fold_{modality}': self.loss_weights['fold'] *
            grid_fold_loss(grid, self.fold_margin),
            f'hgd_alpha_{modality}': torch.as_tensor(
                sample_alpha, device=density.device).detach().mean(),
        }
        if targets is not None:
            target_map = build_density_targets(
                targets, density.shape[-2:], image.shape[-2:],
                self.target_sigmas, self.target_thresholds,
                density.device, density.dtype)
            aux[f'loss_hgd_map_{modality}'] = self.loss_weights['map'] * \
                F.mse_loss(density, target_map)
        return fused, aux
