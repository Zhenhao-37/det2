# SAR + optical dual-source proxy dataset (10% train subset; full validation set)
sar_classes = ('ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor')
rgb_classes = ('plane', 'baseball-diamond', 'bridge', 'ground-track-field',
               'small-vehicle', 'large-vehicle', 'ship', 'tennis-court',
               'basketball-court', 'storage-tank', 'soccer-ball-field',
               'roundabout', 'harbor', 'swimming-pool', 'helicopter')
branch_field = ['sar', 'rgb']
data_root = 'data/SOI_Det/'
train_data_root = 'data/SOI_Det_proxy10/'
img_size = 800
angle_version = 'le90'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True)

sar_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(img_size, img_size), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='BuildDensityInput', modality='sar'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=(img_size, img_size)),
    dict(type='PadAndFormatDensityInput'),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect',
         keys=['img', 'density_img', 'gt_bboxes', 'gt_labels']),
    dict(type='MultiBranch', branch_field=branch_field, sar=True),
]

rgb_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RResize', img_scale=(img_size, img_size)),
    dict(type='RRandomFlip', flip_ratio=[0.25, 0.25, 0.25],
         direction=['horizontal', 'vertical', 'diagonal'],
         version=angle_version),
    dict(type='PolyRandomRotate', rotate_ratio=0.5, angles_range=180,
         auto_bound=False, rect_classes=[9, 11],
         version=angle_version),
    dict(type='BuildDensityInput', modality='rgb'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=(img_size, img_size)),
    dict(type='PadAndFormatDensityInput'),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect',
         keys=['img', 'density_img', 'gt_bboxes', 'gt_labels']),
    dict(type='MultiBranch', branch_field=branch_field, rgb=True),
]

sar_test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=(img_size, img_size), flip=False,
         transforms=[
             dict(type='Resize', keep_ratio=True),
             dict(type='RandomFlip'),
             dict(type='BuildDensityInput', modality='sar'),
             dict(type='Normalize', **img_norm_cfg),
             dict(type='Pad', size_divisor=32),
             dict(type='PadAndFormatDensityInput'),
             dict(type='ImageToTensor', keys=['img']),
             dict(type='Collect_subdataset', keys=['img', 'density_img'],
                  subdataset='sar'),
         ])
]

rgb_test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=(img_size, img_size), flip=False,
         transforms=[
             dict(type='RResize'),
             dict(type='BuildDensityInput', modality='rgb'),
             dict(type='Normalize', **img_norm_cfg),
             dict(type='Pad', size_divisor=32),
             dict(type='PadAndFormatDensityInput'),
             dict(type='DefaultFormatBundle'),
             dict(type='Collect_subdataset', keys=['img', 'density_img'],
                  subdataset='rgb'),
         ])
]

sar_train_dataset = dict(
    type='SARDet_hbb_trisource',
    classes=sar_classes,
    ann_file=train_data_root + 'SARDet_50K/Annotations/after_merge_train.json',
    img_prefix=train_data_root + 'SARDet_50K/JPEGImages/',
    pipeline=sar_train_pipeline)

rgb_train_dataset = dict(
    type='SARDetDotaIFRedDataset',
    classes=rgb_classes,
    ann_file=train_data_root + 'DOTA_800pix/train/annfiles/',
    img_prefix=train_data_root + 'DOTA_800pix/train/images/',
    cache_annotations='cache/rgb_train_dual_proxy10/cache_annotations.pkl',
    cache_filtered='cache/rgb_train_dual_proxy10/cache_filtered.pkl',
    pipeline=rgb_train_pipeline,
    version=angle_version)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(type='ConcatDataset',
               datasets=[sar_train_dataset, rgb_train_dataset]),
    val=dict(
        type='SARDet_hbb_trisource',
        classes=sar_classes,
        ann_file=data_root + 'SARDet_50K/Annotations/after_merge_test.json',
        img_prefix=data_root + 'SARDet_50K/JPEGImages/',
        pipeline=sar_test_pipeline),
    val_2=dict(
        type='SARDetDotaIFRedDataset',
        classes=rgb_classes,
        ann_file=data_root + 'DOTA_800pix/val/annfiles/',
        img_prefix=data_root + 'DOTA_800pix/val/images/',
        cache_annotations='cache/rgb_val_dual/cache_annotations.pkl',
        cache_filtered='cache/rgb_val_dual/cache_filtered.pkl',
        pipeline=rgb_test_pipeline,
        version=angle_version),
    test=dict(
        type='SARDet_hbb_trisource',
        classes=sar_classes,
        ann_file=data_root + 'SARDet_50K/Annotations/after_merge_test.json',
        img_prefix=data_root + 'SARDet_50K/JPEGImages/',
        pipeline=sar_test_pipeline),
    train_dataloader=dict(multi_datasets=True, source_ratio=[1, 1]),
    val_dataloader=dict(samples_per_gpu=2, workers_per_gpu=2),
    test_dataloader=dict(samples_per_gpu=2, workers_per_gpu=2))


