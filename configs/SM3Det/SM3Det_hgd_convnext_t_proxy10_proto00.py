_base_ = ['./SM3Det_hgd_convnext_t_proxy10.py']

# Experiment D: isolate the effect of prototype alignment.
work_dir = './work_dirs/b4-v2-proxy10-proto00'
model = dict(
    prototype_align=dict(
        loss_weight=0.0,
        rotate_sampling=False))
