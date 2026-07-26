_base_ = ['./SM3Det_hgd_convnext_t_proxy10.py']

# Experiment B: use OBB-angle-aware prototype region sampling.
work_dir = './work_dirs/b4-v2-proxy10-rotpool'
model = dict(
    prototype_align=dict(rotate_sampling=True))
