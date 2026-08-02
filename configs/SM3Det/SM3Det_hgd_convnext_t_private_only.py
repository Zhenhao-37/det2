_base_ = ['./SM3Det_hgd_convnext_t.py']

work_dir = './work_dirs/b4-v3-private-only'
model = dict(
    private_adapter_channels=64,
    private_adapter_domains=('sar', 'rgb'),
    prototype_align=None)
load_from = None
resume_from = None
optimizer_config = dict(type='FiniteGradientCumulativeFp16OptimizerHook')
