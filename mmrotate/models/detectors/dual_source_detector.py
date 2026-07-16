import torch
from mmdet.core import bbox2result

from ..builder import ROTATED_DETECTORS
from .trisource_H1stage_R2stage_detector import TriSourceDetector


@ROTATED_DETECTORS.register_module()
class DualSourceDetector(TriSourceDetector):

    def __init__(self, backbone, neck=None, rgb_rpn_head=None,
                 rgb_roi_head=None, rgb_train_cfg=None, rgb_test_cfg=None,
                 sar_bbox_head=None, sar_train_cfg=None, sar_test_cfg=None,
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

        features, aux = self.extract_feat(
            batch_inputs, density_inputs, domains,
            hgd_targets=target_inputs, img_metas=meta_inputs)
        losses = {key: value for key, value in aux.items()
                  if key.startswith('loss_')}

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
        features = features[domain]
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
        features = features['rgb']
        outputs = self.rgb_rpn_head(features)
        proposals = torch.randn(1000, 5, device=img.device)
        return outputs + self.rgb_roi_head.forward_dummy(features, proposals)
