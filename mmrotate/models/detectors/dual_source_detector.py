import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.core import bbox2result

from ..builder import ROTATED_DETECTORS
from .trisource_H1stage_R2stage_detector import TriSourceDetector


class ResidualFeatureAdapter(nn.Module):

    def __init__(self, channels=256, hidden_channels=64):
        super().__init__()
        if channels <= 0 or hidden_channels <= 0:
            raise ValueError('channels and hidden_channels must be positive')
        self.layers = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, feature):
        return feature + self.layers(feature)


class ClassScalePrototypeAligner(nn.Module):

    def __init__(self, in_channels=256,
                 class_pairs=((0, 6), (4, 2), (5, 12)),
                 scale_thresholds=(32.0, 96.0), temperature=0.1,
                 loss_weight=0.1, ema_momentum=0.99,
                 min_anchor_count=1, small_pool_grid=3,
                 medium_pool_edges=True, class_margin=0.05,
                 rotate_sampling=False, rgb_teacher=False):
        super().__init__()
        if not class_pairs:
            raise ValueError('class_pairs must not be empty')
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        if not 0 <= ema_momentum < 1:
            raise ValueError('ema_momentum must be in [0, 1)')
        if min_anchor_count < 1:
            raise ValueError('min_anchor_count must be positive')
        if small_pool_grid != 3:
            raise ValueError('small_pool_grid currently supports only 3')
        self.register_buffer(
            'class_pairs', torch.as_tensor(class_pairs, dtype=torch.long))
        self.register_buffer(
            'scale_thresholds',
            torch.as_tensor(scale_thresholds, dtype=torch.float32))
        self.temperature = float(temperature)
        self.loss_weight = float(loss_weight)
        self.ema_momentum = float(ema_momentum)
        self.min_anchor_count = int(min_anchor_count)
        self.small_pool_grid = int(small_pool_grid)
        self.medium_pool_edges = bool(medium_pool_edges)
        self.class_margin = float(class_margin)
        self.rotate_sampling = bool(rotate_sampling)
        self.rgb_teacher = bool(rgb_teacher)
        prototype_count = len(class_pairs) * (len(scale_thresholds) + 1)
        prototypes = torch.empty(prototype_count, in_channels)
        nn.init.normal_(prototypes, std=0.02)
        self.register_buffer('prototypes', prototypes)
        self.register_buffer(
            'prototype_counts', torch.zeros(prototype_count, dtype=torch.long))

    def _common_labels(self, labels, domain):
        column = 0 if domain == 'sar' else 1
        common = labels.new_full(labels.shape, -1)
        for index, label in enumerate(self.class_pairs[:, column]):
            common[labels == label] = index
        return common

    @staticmethod
    def _box_extent(boxes):
        if boxes.shape[-1] == 4:
            centers = torch.stack(
                ((boxes[:, 0] + boxes[:, 2]) / 2,
                 (boxes[:, 1] + boxes[:, 3]) / 2), dim=1)
            width = (boxes[:, 2] - boxes[:, 0]).clamp_min(0)
            height = (boxes[:, 3] - boxes[:, 1]).clamp_min(0)
        elif boxes.shape[-1] >= 5:
            centers = boxes[:, :2]
            width = boxes[:, 2].clamp_min(0)
            height = boxes[:, 3].clamp_min(0)
        else:
            raise ValueError('boxes must be HBB or OBB tensors')
        return centers, width, height

    @classmethod
    def _box_geometry(cls, boxes):
        centers, width, height = cls._box_extent(boxes)
        return centers, torch.sqrt(width * height)

    def _sampling_points(self, centers, widths, heights, scale,
                         image_w, image_h, angles=None):
        """Return normalized pooling points for one object scale group."""
        if scale == 0:
            offsets = centers.new_tensor((
                (-0.25, -0.25), (0.0, -0.25), (0.25, -0.25),
                (-0.25, 0.0), (0.0, 0.0), (0.25, 0.0),
                (-0.25, 0.25), (0.0, 0.25), (0.25, 0.25)))
            offsets = offsets.unsqueeze(0)
        elif scale == 1 and self.medium_pool_edges:
            offsets = centers.new_tensor((
                (0.0, 0.0), (-0.35, 0.0), (0.35, 0.0),
                (0.0, -0.35), (0.0, 0.35)))
        else:
            offsets = centers.new_zeros((1, 1, 2))
        offsets = offsets * torch.stack(
            (widths, heights), dim=1)[:, None, :]
        if self.rotate_sampling and angles is not None:
            cos_theta = angles.cos()[:, None]
            sin_theta = angles.sin()[:, None]
            x, y = offsets[..., 0], offsets[..., 1]
            offsets = torch.stack((
                x * cos_theta - y * sin_theta,
                x * sin_theta + y * cos_theta), dim=-1)
        points = centers[:, None, :] + offsets
        points = torch.stack((
            points[..., 0].clamp(0, max(image_w - 1, 0)),
            points[..., 1].clamp(0, max(image_h - 1, 0))), dim=-1)
        return torch.stack((
            points[..., 0] * 2 / max(image_w - 1, 1) - 1,
            points[..., 1] * 2 / max(image_h - 1, 1) - 1), dim=-1)

    def _domain_samples(self, features, boxes, labels, metas, domain):
        vectors = []
        targets = []
        thresholds = self.scale_thresholds.to(features[0].device)
        scale_count = thresholds.numel() + 1
        for batch_index, (image_boxes, image_labels, meta) in enumerate(
                zip(boxes, labels, metas)):
            common = self._common_labels(image_labels, domain)
            valid = common >= 0
            if not valid.any():
                continue
            valid_boxes = image_boxes[valid]
            centers, widths, heights = self._box_extent(valid_boxes)
            if self.rotate_sampling and valid_boxes.shape[-1] >= 5:
                angles = valid_boxes[:, 4]
            else:
                angles = None
            sizes = torch.sqrt(widths * heights)
            common = common[valid]
            scales = torch.bucketize(sizes, thresholds)
            image_shape = meta.get('img_shape', meta.get('pad_shape'))
            if image_shape is None:
                raise ValueError('img_shape or pad_shape is required')
            image_h, image_w = image_shape[:2]
            for scale in scales.unique():
                selected = scales == scale
                level = min(int(scale), len(features) - 1)
                points = self._sampling_points(
                    centers[selected], widths[selected], heights[selected],
                    int(scale), image_w, image_h,
                    None if angles is None else angles[selected])
                grid = points.reshape(1, 1, -1, 2).to(
                    dtype=features[level].dtype)
                sampled = F.grid_sample(
                    features[level][batch_index:batch_index + 1], grid,
                    mode='bilinear', padding_mode='border',
                    align_corners=True)
                sample_count = points.shape[1]
                sampled = sampled[0, :, 0].reshape(
                    features[level].shape[1], -1, sample_count).mean(dim=-1)
                vectors.append(sampled.transpose(0, 1))
                targets.append(common[selected] * scale_count + scale)
        return vectors, targets

    @torch.no_grad()
    def _update_prototypes(self, vectors, targets):
        for target in targets.unique().tolist():
            target = int(target)
            selected = targets == target
            mean = F.normalize(vectors[selected].mean(dim=0, keepdim=True), dim=1)[0]
            if self.prototype_counts[target] == 0:
                self.prototypes[target].copy_(mean)
            else:
                updated = (self.ema_momentum * self.prototypes[target] +
                           (1.0 - self.ema_momentum) * mean)
                self.prototypes[target].copy_(F.normalize(updated, dim=0))
            self.prototype_counts[target].add_(int(selected.sum()))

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

    def forward(self, features, boxes, labels, metas):
        if self.rgb_teacher:
            rgb_vectors, rgb_targets = self._domain_samples(
                features['rgb'], boxes['rgb'], labels['rgb'], metas['rgb'],
                'rgb')
            if rgb_vectors:
                teacher_vectors = F.normalize(
                    torch.cat(rgb_vectors).detach().float(), dim=1)
                teacher_targets = torch.cat(rgb_targets).to(
                    device=teacher_vectors.device, dtype=torch.long)
                self._update_prototypes(teacher_vectors, teacher_targets)

            sar_vectors, sar_targets = self._domain_samples(
                features['sar'], boxes['sar'], labels['sar'], metas['sar'],
                'sar')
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
                features[domain], boxes[domain], labels[domain],
                metas[domain], domain)
            vectors.extend(domain_vectors)
            targets.extend(domain_targets)
        if not vectors:
            return self.prototypes.sum() * 0
        vectors = torch.cat(vectors)
        targets = torch.cat(targets).to(device=vectors.device, dtype=torch.long)
        self._update_prototypes(
            F.normalize(vectors.detach().float(), dim=1), targets)
        return self._prototype_loss(vectors, targets)


@ROTATED_DETECTORS.register_module()
class DualSourceDetector(TriSourceDetector):

    def __init__(self, backbone, neck=None, rgb_rpn_head=None,
                 rgb_roi_head=None, rgb_train_cfg=None, rgb_test_cfg=None,
                 sar_bbox_head=None, sar_train_cfg=None, sar_test_cfg=None,
                 prototype_align=None,
                 private_adapter_channels=0,
                 private_adapter_domains=('sar', 'rgb'),
                 multi_tasks_reweight=None, reweight_losses=None,
                 train_cfg=None, test_cfg=None, pretrained=None,
                 init_cfg=None):
        super().__init__(
            backbone=backbone, neck=neck, rgb_rpn_head=rgb_rpn_head,
            rgb_roi_head=rgb_roi_head, rgb_train_cfg=rgb_train_cfg,
            rgb_test_cfg=rgb_test_cfg, sar_bbox_head=sar_bbox_head,
            sar_train_cfg=sar_train_cfg, sar_test_cfg=sar_test_cfg,
            multi_tasks_reweight=multi_tasks_reweight,
            reweight_losses=reweight_losses, train_cfg=train_cfg,
            test_cfg=test_cfg, pretrained=pretrained, init_cfg=init_cfg)
        self.train_datasets = ('sar', 'rgb')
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
            level_count = int(self.neck.num_outs)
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

    def _model_device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device('cpu')

    def _gather_branches(self, data, stack=False):
        gathered = {name: [] for name in self.train_datasets}
        for item in data:
            for name in self.train_datasets:
                value = item.get(name)
                if value is not None:
                    gathered[name].append(value)
        device = self._model_device()
        for name, values in gathered.items():
            if values and torch.is_tensor(values[0]):
                values = [value.to(device, non_blocking=True)
                          for value in values]
                gathered[name] = torch.stack(values) if stack else values
        return gathered

    @staticmethod
    def _split_features(features, source_ratio, domains):
        split_levels = [torch.split(level, source_ratio, dim=0)
                        for level in features]
        return {
            domain: tuple(level_parts[index]
                          for level_parts in split_levels)
            for index, domain in enumerate(domains)
        }

    def extract_feat(self, batch_inputs, density_inputs, datasets,
                     hgd_targets=None, img_metas=None):
        features, aux = self.backbone(
            batch_inputs, datasets, density_inputs=density_inputs,
            hgd_targets=hgd_targets, img_metas=img_metas)
        source_ratio = [batch.shape[0] for batch in batch_inputs]
        by_domain = self._split_features(features, source_ratio, datasets)
        if self.with_neck:
            for domain in datasets:
                if domain == 'sar':
                    by_domain[domain] = self.neck(
                        by_domain[domain], start_level=1,
                        add_extra_convs='on_output')
                else:
                    by_domain[domain] = self.neck(by_domain[domain])
        return by_domain, aux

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

    def forward_train(self, img, img_metas, density_img, gt_bboxes,
                      gt_labels, gt_bboxes_ignore=None, gt_masks=None,
                      proposals=None, **kwargs):
        if gt_bboxes_ignore is not None:
            raise NotImplementedError('DualSourceDetector does not use ignored GT')
        images = self._gather_branches(img, stack=True)
        densities = self._gather_branches(density_img, stack=True)
        metas = self._gather_branches(img_metas)
        boxes = self._gather_branches(gt_bboxes)
        labels = self._gather_branches(gt_labels)

        domains = [name for name in self.train_datasets
                   if torch.is_tensor(images[name]) and images[name].shape[0]]
        batch_inputs = [images[name] for name in domains]
        density_inputs = [densities[name] for name in domains]
        target_inputs = [boxes[name] for name in domains]
        meta_inputs = [metas[name] for name in domains]
        self.source_ratio = [batch.shape[0] for batch in batch_inputs]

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

        if 'sar' in features:
            batch_shape = tuple(images['sar'].shape[-2:])
            for meta in metas['sar']:
                meta['batch_input_shape'] = batch_shape
            sar_losses = self.sar_bbox_head.forward_train(
                features['sar'], metas['sar'], boxes['sar'], labels['sar'],
                None)
            losses.update({f'sar_{key}': value
                           for key, value in sar_losses.items()})

        if 'rgb' in features:
            proposal_cfg = self.rgb_train_cfg.get(
                'rpn_proposal', self.rgb_test_cfg.rpn)
            rpn_losses, proposal_list = self.rgb_rpn_head.forward_train(
                features['rgb'], metas['rgb'], boxes['rgb'], gt_labels=None,
                gt_bboxes_ignore=None, proposal_cfg=proposal_cfg, **kwargs)
            losses.update({f'rgb_{key}': value
                           for key, value in rpn_losses.items()})
            roi_losses = self.rgb_roi_head.forward_train(
                features['rgb'], metas['rgb'], proposal_list, boxes['rgb'],
                labels['rgb'], None, gt_masks, **kwargs)
            losses.update({f'rgb_{key}': value
                           for key, value in roi_losses.items()})
        return losses

    @staticmethod
    def _dataset_name(subdataset):
        while isinstance(subdataset, (list, tuple)):
            if not subdataset:
                raise ValueError('subdataset must not be empty')
            subdataset = subdataset[0]
        return subdataset

    def simple_test(self, img, img_metas, density_img, subdataset,
                    proposals=None, rescale=False):
        domain = self._dataset_name(subdataset)
        if domain == 'ifr':
            raise ValueError('Infrared is disabled in DualSourceDetector')
        if domain not in self.train_datasets:
            raise ValueError(f'Unsupported dataset: {domain}')
        if isinstance(density_img, (list, tuple)):
            density_img = density_img[0]
        features, _ = self.extract_feat(
            [img], [density_img], [domain], hgd_targets=[None],
            img_metas=[img_metas])
        features = self._adapt_domain_features(features[domain], domain)
        if domain == 'sar':
            results = self.sar_bbox_head.simple_test(
                features, img_metas, rescale=rescale)
            return [bbox2result(bboxes, labels,
                               self.sar_bbox_head.num_classes)
                    for bboxes, labels in results]
        if proposals is None:
            proposals = self.rgb_rpn_head.simple_test_rpn(
                features, img_metas)
        return self.rgb_roi_head.simple_test(
            features, proposals, img_metas, rescale=rescale)

    def forward_dummy(self, img):
        density = img.detach()
        features, _ = self.extract_feat(
            [img], [density], ['rgb'], hgd_targets=[None], img_metas=[[{}]])
        features = self._detection_features(features)['rgb']
        outputs = self.rgb_rpn_head(features)
        proposals = torch.randn(1000, 5, device=img.device)
        return outputs + self.rgb_roi_head.forward_dummy(features, proposals)
