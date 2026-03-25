# MMAction2 2S-AGCN Configuration for Burpee Action Recognition
# Updated for proper dual-stream fusion with NTU60 pretrained weights

# Base config
_base_ = [
    '../_base_/default_runtime.py',
]

# Model settings for 2S-AGCN (Dual Stream: Joint + Bone)
model = dict(
    type='RecognizerGCN',
    backbone=dict(
        type='AAGCN',
        gcn_attention=False,  # Set to False to behave as AGCN
        graph_cfg=dict(
            layout='coco',
            mode='stgcn_spatial'
        )
    ),
    cls_head=dict(
        type='GCNHead',
        num_classes=7,
        in_channels=256,
        loss_cls=dict(type='CrossEntropyLoss')
    )
)

# 2S-AGCN specific settings for dual-stream fusion
# model settings for two-stream training
model_cfg = dict(
    type='RecognizerGCN',
    backbone=dict(
        type='AAGCN',
        gcn_attention=False,  # Set to False to behave as AGCN
        graph_cfg=dict(layout='coco', mode='stgcn_spatial')
    ),
    cls_head=dict(
        type='GCNHead',
        num_classes=7,
        in_channels=256
    )
)

# Modality settings
# We use two streams: joint (original coordinates) and bone (directional vectors)
modalities = ['joint', 'bone']

# Fusion strategy
fusion = 'score'  # Score-level fusion for joint + bone streams
fusion_weights = [0.5, 0.5]  # Equal weight for joint and bone

# Pretrained weights
# These will be loaded via the script
pretrained = {
    'joint': 'checkpoints/mmaction2/2s-agcn_joint_ntu60.pth',
    'bone': 'checkpoints/mmaction2/2s-agcn_bone_ntu60.pth',
}

# Dataset settings
dataset_type = 'PoseDataset'
data_root = 'data/burpee/'
ann_file_train = 'data/burpee/train_annotations.pkl'
ann_file_val = 'data/burpee/val_annotations.pkl'
ann_file_test = 'data/burpee/test_annotations.pkl'

# Pipeline settings
train_pipeline = [
    dict(type='UniformSampleFrames', clip_len=100),
    dict(type='PoseDecode'),
    dict(type='PoseCompact', hw_ratio=1., allow_imgpad=True),
    dict(type='Resize', scale=(-1, 64)),
    dict(type='RandomResizedCrop', area_range=(0.56, 1.0)),
    dict(type='Resize', scale=(56, 56), keep_ratio=False),
    dict(type='Flip', flip_ratio=0.5, left_kp=[1, 3, 5, 7, 9, 11, 13, 15],
         right_kp=[2, 4, 6, 8, 10, 12, 14, 16]),
    dict(type='GeneratePoseTarget', sigma=0.6, use_score=True, with_kp=True, with_limb=False),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs')
]

val_pipeline = [
    dict(type='UniformSampleFrames', clip_len=100, num_clips=1, test_mode=True),
    dict(type='PoseDecode'),
    dict(type='PoseCompact', hw_ratio=1., allow_imgpad=True),
    dict(type='Resize', scale=(-1, 64)),
    dict(type='CenterCrop', crop_size=56),
    dict(type='GeneratePoseTarget', sigma=0.6, use_score=True, with_kp=True, with_limb=False),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs')
]

test_pipeline = [
    dict(type='UniformSampleFrames', clip_len=100, num_clips=10, test_mode=True),
    dict(type='PoseDecode'),
    dict(type='PoseCompact', hw_ratio=1., allow_imgpad=True),
    dict(type='Resize', scale=(-1, 64)),
    dict(type='CenterCrop', crop_size=56),
    dict(type='GeneratePoseTarget', sigma=0.6, use_score=True, with_kp=True, with_limb=False),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs')
]

# Dataloader settings
train_dataloader = dict(
    batch_size=16,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_train,
        pipeline=train_pipeline
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_val,
        pipeline=val_pipeline,
        test_mode=True
    )
)

test_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_test,
        pipeline=test_pipeline,
        test_mode=True
    )
)

# Training settings
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.1, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=40, norm_type=2)
)

# Learning rate scheduler
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=True, end=10, begin=0),
    dict(type='CosineAnnealingLR', T_max=70, by_epoch=True, begin=10, end=80)
]

# Training loop
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=80, val_interval=10)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# Evaluation
val_evaluator = dict(type='AccMetric')
test_evaluator = dict(type='AccMetric')

# Runtime settings
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=20),
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=3)
)

# Category mapping for burpee phases
classes = [
    'standing',      # 0: 站立姿势
    'squat',         # 1: 下蹲姿势
    'plank_down',    # 2: 俯卧撑下降
    'plank_up',      # 3: 俯卧撑上升
    'jump_forward',  # 4: 向前跳跃
    'stand_up',      # 5: 站起
    'complete',      # 6: 动作完成
]

# NTU60 pretrained model URLs
# Joint stream: https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221222-4c0ed77e.pth
# Bone stream: https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d_20221222-293878b5.pth

# Load pretrained weights (optional - set via script)
# load_from = pretrained['joint']
# resume = False
