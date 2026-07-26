_base_ = ['./SM3Det_hgd_convnext_t.py']

work_dir = './work_dirs/b4-v2-proto05'
model = dict(prototype_align=dict(loss_weight=0.05, rotate_sampling=False))
load_from = None
resume_from = None
