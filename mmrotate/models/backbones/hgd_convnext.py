import torch

from ..builder import ROTATED_BACKBONES
from .convnext_moe import ConvNeXt_moe_MultiInput
from .hgd_modules import HGDStage0


@ROTATED_BACKBONES.register_module()
class HGDConvNeXtMultiInput(ConvNeXt_moe_MultiInput):

    def __init__(self, hgd_enabled=True, alpha_sar=0.02, alpha_rgb=0.02,
                 density_size=256, deform_output_size=512,
                 max_flow_px=2.0, target_sigmas=(20.0, 40.0, 60.0),
                 target_thresholds=(32.0, 96.0), adaptive_alpha=True,
                 consistency_blur_kernel=3, fold_margin=0.0,
                 hgd_loss_weights=None,
                 **kwargs):
        super().__init__(**kwargs)
        if self.MoE_Block_inds[0]:
            raise ValueError('HGD Stage-0 must not contain MoE blocks')
        self.hgd_enabled = hgd_enabled
        self.hgd_stage0 = HGDStage0(
            self.channels[0], alpha_sar=alpha_sar, alpha_rgb=alpha_rgb,
            density_size=density_size, deform_output_size=deform_output_size,
            max_flow_px=max_flow_px, target_sigmas=target_sigmas,
            target_thresholds=target_thresholds,
            adaptive_alpha=adaptive_alpha,
            consistency_blur_kernel=consistency_blur_kernel,
            fold_margin=fold_margin,
            loss_weights=hgd_loss_weights)

    @staticmethod
    def _unpack_legacy(output):
        if (isinstance(output, tuple) and len(output) == 2 and
                isinstance(output[0], tuple) and
                torch.is_tensor(output[1])):
            return output[0], {'loss_gate': output[1]}
        return output, {}

    def _shared_stage0(self, image):
        feature = self.dataset_stems['single'](image)
        feature = self.downsample_layers[0](feature)
        for block in self.stages[0]:
            feature, gate_loss = block(feature)
            if gate_loss is not None:
                raise RuntimeError('MoE is not supported inside HGD Stage-0')
        return feature

    @staticmethod
    def _as_input_list(inputs, datasets):
        if torch.is_tensor(inputs):
            inputs = [inputs]
        if not isinstance(inputs, (list, tuple)):
            raise TypeError('inputs must be a tensor or an ordered tensor list')
        if len(inputs) != len(datasets):
            raise ValueError('inputs and datasets must have the same length')
        return list(inputs)

    def forward(self, inputs, datasets=('single',), density_inputs=None,
                hgd_targets=None, img_metas=None):
        datasets = list(datasets)
        inputs = self._as_input_list(inputs, datasets)
        all_disabled = all(
            self.hgd_stage0.alpha.get(name, 0) == 0 for name in datasets)
        if not self.hgd_enabled or all_disabled:
            legacy_inputs = inputs[0] if len(inputs) == 1 else inputs
            return self._unpack_legacy(super().forward(
                legacy_inputs, datasets))

        if density_inputs is None:
            raise ValueError('density_inputs are required while HGD is enabled')
        density_inputs = list(density_inputs)
        if len(density_inputs) != len(inputs):
            raise ValueError('density_inputs must match inputs order and length')
        if hgd_targets is None:
            hgd_targets = [None] * len(inputs)
        if len(hgd_targets) != len(inputs):
            raise ValueError('hgd_targets must match inputs order and length')
        if img_metas is not None and len(img_metas) != len(inputs):
            raise ValueError('img_metas must match inputs order and length')

        c2_features = []
        aux = {}
        for image, density_input, modality, targets in zip(
                inputs, density_inputs, datasets, hgd_targets):
            if modality not in ('sar', 'rgb'):
                raise ValueError(f'Unsupported HGD dataset: {modality}')
            c2, modality_aux = self.hgd_stage0(
                image, density_input, modality, self._shared_stage0,
                targets=targets)
            c2_features.append(c2)
            aux.update(modality_aux)

        feature = torch.cat(c2_features, dim=0)
        outputs = []
        if 0 in self.out_indices:
            outputs.append(self.norm0(feature))

        gate_losses = []
        for stage_index in range(1, self.num_stages):
            feature = self.downsample_layers[stage_index](feature)
            for block in self.stages[stage_index]:
                feature, gate_loss = block(feature)
                if gate_loss is not None:
                    gate_losses.append(gate_loss)
            if stage_index in self.out_indices:
                norm = getattr(self, f'norm{stage_index}')
                outputs.append(norm(feature))

        if gate_losses:
            aux['loss_gate'] = sum(gate_losses) / len(gate_losses)
        return tuple(outputs), aux
