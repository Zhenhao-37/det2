_base_ = [
    '../_base_/datasets/SO_Det.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py',
]

angle_version = 'le90'
source_ratio = [1, 1]
model = dict(
    type='DualSourceDetector',
    backbone=dict(
        type='HGDConvNeXtMultiInput',
        arch='tiny',
        MoE_Block_inds=[[], [], [0, 2, 4, 6, 8], [0, 2]],
        num_experts=8,
        top_k=2,
        hgd_enabled=True,
        alpha_sar=0.02,
        alpha_rgb=0.02,
        density_size=256,
        deform_output_size=512,
        max_flow_px=2.0,
        target_sigmas=(20.0, 40.0, 60.0),
        target_thresholds=(32.0, 96.0),
        adaptive_alpha=True,
        consistency_blur_kernel=3,
        fold_margin=0.0,
        hgd_loss_weights=dict(
            map=0.1, grid=0.5, flow=0.0, consistency=0.05, fold=0.1),
        drop_path_rate=0.1,
        init_cfg=dict(
            type='Pretrained', prefix='backbone',
            checkpoint='../data/pretrained/convnext-tiny.pth')),
    prototype_align=dict(
        in_channels=256,
        class_pairs=((0, 6), (4, 2), (5, 12)),
        scale_thresholds=(32.0, 96.0),
        temperature=0.1,
        loss_weight=0.1,
        ema_momentum=0.99,
        min_anchor_count=1,
        small_pool_grid=3,
        medium_pool_edges=True,
        class_margin=0.05),
    neck=dict(
        type='MultitaskFPN',
        in_channels=[96, 192, 384, 768],
        out_channels=256,
        extra_level=1,
        add_extra_convs='on_output',
        num_outs=5),
    sar_bbox_head=dict(
        type='GFLHead',
        num_classes=6,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator', ratios=[1.0], octave_base_scale=8,
            scales_per_octave=1, strides=[8, 16, 32, 64, 128]),
        loss_cls=dict(
            type='QualityFocalLoss', use_sigmoid=True, beta=2.0,
            loss_weight=1.0),
        loss_dfl=dict(type='DistributionFocalLoss', loss_weight=0.25),
        reg_max=16,
        loss_bbox=dict(type='GIoULoss', loss_weight=2.0)),
    rgb_rpn_head=dict(
        type='OrientedRPNHead',
        in_channels=256,
        feat_channels=256,
        version=angle_version,
        anchor_generator=dict(
            type='AnchorGenerator', scales=[8], ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64]),
        bbox_coder=dict(
            type='MidpointOffsetCoder', angle_range=angle_version,
            target_means=[0.0] * 6,
            target_stds=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5]),
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(
            type='SmoothL1Loss', beta=0.1111111111111111,
            loss_weight=1.0)),
    rgb_roi_head=dict(
        type='OrientedStandardRoIHead',
        bbox_roi_extractor=dict(
            type='RotatedSingleRoIExtractor',
            roi_layer=dict(
                type='RoIAlignRotated', out_size=7, sample_num=2,
                clockwise=True),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]),
        bbox_head=dict(
            type='RotatedShared2FCBBoxHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=15,
            bbox_coder=dict(
                type='DeltaXYWHAOBBoxCoder', angle_range=angle_version,
                norm_factor=None, edge_swap=True, proj_xy=True,
                target_means=(0.0, 0.0, 0.0, 0.0, 0.0),
                target_stds=(0.1, 0.1, 0.2, 0.2, 0.1)),
            reg_class_agnostic=True,
            loss_cls=dict(
                type='CrossEntropyLoss', use_sigmoid=False,
                loss_weight=1.0),
            loss_bbox=dict(
                type='SmoothL1Loss', beta=1.0, loss_weight=1.0))),
    sar_train_cfg=dict(
        assigner=dict(type='ATSSAssigner', topk=9),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    sar_test_cfg=dict(
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type='nms', iou_threshold=0.6),
        max_per_img=100),
    rgb_train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='MaxIoUAssigner', pos_iou_thr=0.7,
                neg_iou_thr=0.3, min_pos_iou=0.3,
                match_low_quality=True, gpu_assign_thr=600,
                ignore_iof_thr=-1),
            sampler=dict(
                type='RandomSampler', num=256, pos_fraction=0.5,
                neg_pos_ub=-1, add_gt_as_proposals=False),
            allowed_border=0,
            pos_weight=-1,
            debug=False),
        rpn_proposal=dict(
            nms_pre=2000, max_per_img=2000,
            nms=dict(type='nms', iou_threshold=0.8),
            min_bbox_size=0),
        rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner', pos_iou_thr=0.5,
                neg_iou_thr=0.5, min_pos_iou=0.5,
                match_low_quality=False, gpu_assign_thr=600,
                iou_calculator=dict(type='RBboxOverlaps2D'),
                ignore_iof_thr=-1),
            sampler=dict(
                type='RRandomSampler', num=512, pos_fraction=0.25,
                neg_pos_ub=-1, add_gt_as_proposals=True),
            pos_weight=-1,
            debug=False)),
    rgb_test_cfg=dict(
        rpn=dict(
            nms_pre=2000, max_per_img=2000,
            nms=dict(type='nms', iou_threshold=0.8),
            min_bbox_size=0),
        rcnn=dict(
            nms_pre=2000,
            min_bbox_size=0,
            score_thr=0.05,
            nms=dict(iou_thr=0.1),
            max_per_img=2000)))

optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=0.0001,
    betas=(0.9, 0.999),
    weight_decay=0.05,
    paramwise_cfg=dict(custom_keys={
        'sar_bbox_head': dict(lr_mult=1.0),
        'rgb_rpn_head': dict(lr_mult=1.0),
        'rgb_roi_head': dict(lr_mult=1.0),
        'backbone': dict(lr_mult=1.0),
        'neck': dict(lr_mult=1.0),
    }))
optimizer_config = dict(
    type='GradientCumulativeFp16OptimizerHook',
    cumulative_iters=8,
    loss_scale='dynamic',
    grad_clip=dict(max_norm=35, norm_type=2))

iters_per_epoch = 35644
runner = dict(
    _delete_=True, type='IterBasedRunner', max_iters=iters_per_epoch * 12)
lr_config = dict(
    policy='dynamic',
    extra_args=dict(
        T=3, b=0.4, ema=0.001,
        backbone_policy='sigmoid_kl', head_policy='normal'),
    reweight_losses=dict(
        sar_loss_cls='sar_bbox_head',
        sar_loss_bbox='sar_bbox_head',
        sar_loss_dfl='sar_bbox_head',
        rgb_loss_rpn_cls='rgb_rpn_head',
        rgb_loss_rpn_bbox='rgb_rpn_head',
        rgb_loss_cls='rgb_roi_head',
        rgb_loss_bbox='rgb_roi_head',
        loss_hgd_map_sar='backbone',
        loss_hgd_grid_sar='backbone',
        loss_hgd_flow_sar='backbone',
        loss_hgd_consistency_sar='backbone',
        loss_hgd_fold_sar='backbone',
        loss_hgd_map_rgb='backbone',
        loss_hgd_grid_rgb='backbone',
        loss_hgd_flow_rgb='backbone',
        loss_hgd_consistency_rgb='backbone',
        loss_hgd_fold_rgb='backbone',
        loss_gate='backbone',
        loss_proto_align='backbone'),
    warmup='linear', warmup_iters=500,
    warmup_ratio=1.0 / 3, step=[iters_per_epoch * 8,
                               iters_per_epoch * 11])
checkpoint_config = dict(interval=iters_per_epoch)
evaluation = dict(interval=iters_per_epoch, metric='bbox', classwise=True)
evaluation2 = dict(interval=iters_per_epoch, metric='mAP')

data = dict(
    samples_per_gpu=sum(source_ratio),
    train_dataloader=dict(multi_datasets=True, source_ratio=source_ratio))
