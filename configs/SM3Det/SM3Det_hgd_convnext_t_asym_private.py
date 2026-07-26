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
