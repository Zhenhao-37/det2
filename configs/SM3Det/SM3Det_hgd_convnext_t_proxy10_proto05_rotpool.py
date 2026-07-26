_base_ = ['./SM3Det_hgd_convnext_t_proxy10.py']

# Experiment C: reduced prototype weight with OBB-angle-aware sampling.
work_dir = './work_dirs/b4-v2-proxy10-proto05-rotpool'
model = dict(
    prototype_align=dict(
        loss_weight=0.05,
        rotate_sampling=True))
