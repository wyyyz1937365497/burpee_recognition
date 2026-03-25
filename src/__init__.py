"""
波比跳动作识别系统

Burpee Action Recognition System

主要模块:
- SkeletonExtractor: 骨骼提取 (支持 YOLOv8-Pose)
- ActionRecognizer: 动作识别 (STGCN/AGCN/2S-AGCN)
- BurpeeStateMachine: 状态机验证
- VideoVisualizer: 视频可视化
- BurpeeInferencePipeline: 端到端推理流水线
"""

from .skeleton_extractor import (
    SkeletonExtractor,
    CachedSkeletonExtractor,
    DummySkeletonExtractor
)

from .action_recognizer import (
    ActionRecognizer,
    SlidingWindowRecognizer,
    StreamingRecognizer,
    MultiStreamRecognizer,
    DummyActionRecognizer
)

from .state_machine import (
    BurpeeState,
    StateTransition,
    BurpeeStateMachine,
    StateValidator,
    map_prediction_to_state
)

from .skeleton_preprocessor import (
    SkeletonModality,
    DataFormat,
    SkeletonPreprocessor,
    StreamingPreprocessor
)

from .video_visualizer import (
    OverlayStyle,
    VisualizationConfig,
    VideoVisualizer,
    RealtimeVisualizer,
    create_annotated_video,
    create_side_by_side_comparison
)

from .inference_pipeline import (
    BurpeeResult,
    BurpeeInferencePipeline,
    RealtimeBurpeeTracker,
    create_pipeline,
    draw_skeleton_on_frame
)

__version__ = "1.0.0"
__all__ = [
    # Skeleton extraction
    "SkeletonExtractor",
    "CachedSkeletonExtractor",
    "DummySkeletonExtractor",

    # Action recognition
    "ActionRecognizer",
    "SlidingWindowRecognizer",
    "StreamingRecognizer",
    "MultiStreamRecognizer",
    "DummyActionRecognizer",

    # State machine
    "BurpeeState",
    "StateTransition",
    "BurpeeStateMachine",
    "StateValidator",
    "map_prediction_to_state",

    # Preprocessing
    "SkeletonModality",
    "DataFormat",
    "SkeletonPreprocessor",
    "StreamingPreprocessor",

    # Visualization
    "OverlayStyle",
    "VisualizationConfig",
    "VideoVisualizer",
    "RealtimeVisualizer",
    "create_annotated_video",
    "create_side_by_side_comparison",

    # Pipeline
    "BurpeeResult",
    "BurpeeInferencePipeline",
    "RealtimeBurpeeTracker",
    "create_pipeline",
    "draw_skeleton_on_frame",
]
