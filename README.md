# 波比跳动作识别系统

基于MMAction2的波比跳（Burpee）动作识别系统，能够：
- 识别视频中人物的波比跳动作
- 精确识别每个动作阶段（站立、下蹲、俯卧撑、跳跃等）
- 统计完成次数并评估动作质量
- 生成带标注的可视化视频

## 系统架构

```
视频输入 → 骨骼提取 → 动作识别 → 状态机验证 → 结果输出
   ↓           ↓           ↓           ↓           ↓
 .mp4文件    YOLO-Pose   2S-AGCN    7阶段FSM    标注视频+JSON
```

### 7个动作阶段

| 阶段 | 英文 | 说明 |
|------|------|------|
| 1 | standing | 站立姿势 |
| 2 | squat | 下蹲姿势 |
| 3 | plank_down | 俯卧撑下降 |
| 4 | plank_up | 俯卧撑上升 |
| 5 | jump_forward | 向前跳跃 |
| 6 | stand_up | 站起 |
| 7 | complete | 动作完成 |

## 环境安装

### 1. 安装依赖

```bash
# 基础依赖
pip install -r requirements.txt

# 如果使用GPU，请先安装CUDA版本的PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. 安装YOLOv8-Pose（推荐）

```bash
pip install ultralytics
```

首次运行时会自动下载 `yolov8n-pose.pt` 模型（约6MB）。

## 预训练权重下载

### 必需的权重文件

用于动作识别的MMAction2模型权重：

| 模型 | 文件名 | 大小 | 用途 | 下载链接 |
|------|--------|------|------|----------|
| 2S-AGCN (Joint) | `2s-agcn_joint_ntu60.pth` | ~14MB | 关节点流识别 | [下载](https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221222-4c0ed77e.pth) |
| 2S-AGCN (Bone) | `2s-agcn_bone_ntu60.pth` | ~14MB | 骨骼向量流识别 | [下载](https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d_20221222-293878b5.pth) |
| ST-GCN | `stgcn_ntu60.pth` | ~12MB | 备用模型 | [下载](https://download.openmmlab.com/mmaction/v1.0/skeleton/stgcn/stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221221-f6766d93.pth) |

### 下载方法

#### 方法1: 使用下载脚本（推荐）

```bash
python scripts/download_models.py
```

#### 方法2: 手动下载

1. 创建权重目录：
```bash
mkdir -p checkpoints/mmaction2
```

2. 下载权重文件到 `checkpoints/mmaction2/` 目录：
```bash
# 下载 Joint 流模型
wget https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221222-4c0ed77e.pth -O checkpoints/mmaction2/2s-agcn_joint_ntu60.pth

# 下载 Bone 流模型
wget https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d_20221222-293878b5.pth -O checkpoints/mmaction2/2s-agcn_bone_ntu60.pth
```

#### 方法3: 使用模型加载功能

如果不预下载，系统会在首次运行时尝试从OpenMMLab下载，但可能速度较慢。

### 可选权重（MMDetection + MMPose 方案）

如果你想使用传统的MMDetection+MMPose方案（不推荐，速度较慢），需要下载：

| 类型 | 文件名 | 大小 | 下载链接 |
|------|--------|------|----------|
| MMDetection | `faster_rcnn_r50_fpn.pth` | ~167MB | [下载](https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth) |
| MMPose | `rtmpose_m.pth` | ~55MB | [下载](https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192/rtmpose-m_8xb256-420e_coco-256x192-a676fde6_20230504.pth) |

## 快速开始

### 1. 处理单个视频

```bash
# 使用YOLO-Pose（推荐，最快）
python infer_burpee.py --input video.mp4 --output result.mp4

# 使用GPU加速
python infer_burpee.py --input video.mp4 --output result.mp4 --device cuda

# 使用专业级可视化样式
python infer_burpee.py --input video.mp4 --overlay-style professional
```

### 2. 批量处理视频

```bash
python infer_burpee.py --input-dir ./videos --output-dir ./results
```

### 3. 运行演示程序

```bash
# 使用摄像头实时演示
python demo.py --webcam

# 处理示例视频
python demo.py --video input.mp4

# 运行合成数据示例
python demo.py --example
```

## 命令行参数

### 主要参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input` | 输入视频文件路径 | - |
| `--output` | 输出标注视频路径 | 自动生成 |
| `--device` | 运行设备 (cpu/cuda) | cpu |
| `--backend` | 骨骼提取后端 (yolo/mmdet/auto) | auto |
| `--overlay-style` | 可视化样式 (minimal/standard/detailed/professional) | standard |

### 高级参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--window-size` | 滑动窗口大小 | 30 |
| `--stride` | 滑动窗口步长 | 10 |
| `--fps` | 目标处理帧率 | 原视频FPS |
| `--max-frames` | 最大处理帧数 | 无限制 |
| `--show-timeline` | 显示状态时间线 | False |

## 输出结果

### 1. 标注视频 (.mp4)

包含以下信息：
- 骨骼点和骨架连接（颜色随状态变化）
- 当前动作状态
- 完成次数计数器
- 置信度分数
- 质量评分
- 状态时间线（可选）

### 2. JSON结果文件 (.json)

```json
{
  "video_path": "input.mp4",
  "completed_reps": 5,
  "quality_score": 0.82,
  "smoothness": 0.88,
  "consistency": 0.79,
  "state_transitions": [
    {"frame": 30, "from": "standing", "to": "squat", "confidence": 0.92},
    ...
  ],
  "states": ["standing", "squat", ...],
  "confidences": [0.95, 0.92, ...]
}
```

## 项目结构

```
burpee_recognition/
├── infer_burpee.py              # 主推理脚本
├── demo.py                      # 演示脚本
├── requirements.txt             # Python依赖
├── README.md                    # 本文件
│
├── configs/
│   └── action/
│       └── 2s-agcn_burpee.py    # 模型配置文件
│
├── src/
│   ├── skeleton_extractor.py    # 骨骼提取（支持YOLO-Pose）
│   ├── action_recognizer.py     # 动作识别
│   ├── state_machine.py         # 状态机验证
│   ├── skeleton_preprocessor.py # 骨骼预处理
│   ├── video_visualizer.py      # 视频可视化
│   └── inference_pipeline.py    # 推理流水线
│
├── checkpoints/
│   └── mmaction2/
│       ├── 2s-agcn_joint_ntu60.pth   # 关节点流权重
│       └── 2s-agcn_bone_ntu60.pth    # 骨骼向量流权重
│
├── scripts/
│   └── download_models.py       # 权重下载脚本
│
└── input/                       # 测试视频目录
```

## 常见问题

### Q1: 如何选择后端？

| 后端 | 优点 | 缺点 | 推荐场景 |
|------|------|------|----------|
| yolo | 速度快，集成度高 | 精度略低 | 实时应用 |
| mmdet | 精度高 | 速度慢，依赖多 | 离线高精度分析 |
| auto | 自动选择 | - | 通用 |

### Q2: GPU加速需要什么？

- NVIDIA GPU
- CUDA Toolkit
- GPU版本的PyTorch

安装方法：
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Q3: 如何提高识别准确率？

1. 使用更好的预训练权重
2. 增加窗口大小 (`--window-size 48`)
3. 减小滑动步长 (`--stride 5`)
4. 使用双流融合 (Joint + Bone)

### Q4: 处理速度慢怎么办？

1. 使用GPU (`--device cuda`)
2. 使用YOLO后端 (`--backend yolo`)
3. 降低目标帧率 (`--fps 15`)
4. 使用更小的窗口 (`--window-size 24`)

## 性能基准

| 配置 | 处理速度 | 精度 |
|------|----------|------|
| CPU + YOLO | ~5 FPS | 中等 |
| GPU + YOLO | ~30 FPS | 中等 |
| GPU + MMDet | ~15 FPS | 高 |

## 技术细节

### 2S-AGCN 模型

双流自适应图卷积网络，同时处理：
- **Joint流**: 原始关节坐标
- **Bone流**: 骨骼方向向量

双流融合提高识别准确率。

### 状态机验证

7阶段有限状态机确保：
- 状态转换顺序正确
- 每个阶段持续足够时间
- 完整的波比跳周期检测

## 许可证

本项目使用预训练权重来自OpenMMLab，遵循相应的开源许可证。

## 参考资料

- [MMAction2文档](https://mmaction2.readthedocs.io/)
- [YOLOv8文档](https://docs.ultralytics.com/)
- [NTU60数据集](https://rose1.ntu.edu.sg/dataset/actionRecognition/)
