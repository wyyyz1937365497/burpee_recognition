"""
Inference Pipeline Module

This module provides the complete end-to-end pipeline for burpee action recognition.
It integrates skeleton extraction, preprocessing, action recognition, and state machine validation.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import warnings
from dataclasses import dataclass, asdict
import json
from pathlib import Path

from .skeleton_preprocessor import SkeletonModality


@dataclass
class BurpeeResult:
    """Result of burpee action recognition."""
    # Basic predictions
    predictions: List[str]  # Per-frame or per-window predictions
    confidences: List[float]  # Confidence scores

    # State machine results
    states: List[str]  # Actual states after validation
    state_transitions: List[Dict]  # State transition details

    # Counts
    completed_reps: int
    incomplete_reps: int

    # Quality metrics
    quality_score: float
    smoothness: float
    consistency: float

    # Timing
    frame_indices: List[int]
    fps: Optional[float]

    # Detected issues
    issues: List[str]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class BurpeeInferencePipeline:
    """
    Complete inference pipeline for burpee action recognition.

    Pipeline stages:
    1. Skeleton extraction from video/frames
    2. Skeleton preprocessing (normalization, modality computation)
    3. Action recognition (using MMAction2 models)
    4. State machine validation (sequence checking, quality assessment)
    """

    def __init__(self,
                 skeleton_extractor=None,
                 action_recognizer=None,
                 state_machine=None,
                 preprocessor=None,
                 enable_visualization: bool = True):
        """
        Initialize the inference pipeline.

        Args:
            skeleton_extractor: SkeletonExtractor instance
            action_recognizer: ActionRecognizer instance
            state_machine: BurpeeStateMachine instance (created per video)
            preprocessor: SkeletonPreprocessor instance
            enable_visualization: Whether to generate visualizations
        """
        from .skeleton_extractor import SkeletonExtractor, DummySkeletonExtractor
        from .action_recognizer import ActionRecognizer, DummyActionRecognizer
        from .skeleton_preprocessor import SkeletonPreprocessor
        from .state_machine import BurpeeStateMachine

        # Initialize components
        self.skeleton_extractor = skeleton_extractor or DummySkeletonExtractor()
        self.action_recognizer = action_recognizer or DummyActionRecognizer()
        self.preprocessor = preprocessor or SkeletonPreprocessor()
        self.state_machine_class = state_machine or BurpeeStateMachine

        self.enable_visualization = enable_visualization

    def process_video(self,
                     video_path: str,
                     fps: Optional[int] = None,
                     max_frames: Optional[int] = None,
                     person_id: int = 0,
                     sliding_window: bool = True,
                     window_size: int = 30,
                     visualize: bool = False,
                     output_path: Optional[str] = None) -> BurpeeResult:
        """
        Process a video file and return burpee recognition results.

        Args:
            video_path: Path to input video
            fps: Target FPS for processing (None=original)
            max_frames: Maximum frames to process
            person_id: Which person to track
            sliding_window: Whether to use sliding window inference
            window_size: Window size for sliding inference
            visualize: Whether to generate visualization video
            output_path: Path for visualization output

        Returns:
            BurpeeResult with complete analysis
        """
        # Stage 1: Extract skeleton keypoints
        keypoints = self.skeleton_extractor.extract_from_video(
            video_path,
            fps=fps,
            max_frames=max_frames,
            person_id=person_id
        )

        # Get actual FPS
        import cv2
        cap = cv2.VideoCapture(video_path)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        return self._process_keypoints(
            keypoints,
            fps=actual_fps,
            sliding_window=sliding_window,
            window_size=window_size,
            visualize=visualize,
            output_path=output_path
        )

    def process_frames(self,
                      frames: List[np.ndarray],
                      fps: float = 30.0,
                      person_id: int = 0,
                      sliding_window: bool = True,
                      window_size: int = 30) -> BurpeeResult:
        """
        Process a list of frames and return burpee recognition results.

        Args:
            frames: List of image arrays
            fps: Video FPS for timing
            person_id: Which person to track
            sliding_window: Whether to use sliding window inference
            window_size: Window size for sliding inference

        Returns:
            BurpeeResult with complete analysis
        """
        # Extract skeleton keypoints
        keypoints = self.skeleton_extractor.extract_from_frames(
            frames,
            person_id=person_id
        )

        return self._process_keypoints(
            keypoints,
            fps=fps,
            sliding_window=sliding_window,
            window_size=window_size
        )

    def process_keypoints(self,
                         keypoints: np.ndarray,
                         fps: float = 30.0,
                         sliding_window: bool = True,
                         window_size: int = 30) -> BurpeeResult:
        """
        Process pre-extracted keypoints and return results.

        Args:
            keypoints: Keypoints array of shape (T, V, C)
            fps: Video FPS
            sliding_window: Whether to use sliding window inference
            window_size: Window size for sliding inference

        Returns:
            BurpeeResult with complete analysis
        """
        return self._process_keypoints(
            keypoints,
            fps=fps,
            sliding_window=sliding_window,
            window_size=window_size
        )

    def _process_keypoints(self,
                          keypoints: np.ndarray,
                          fps: float,
                          sliding_window: bool,
                          window_size: int,
                          visualize: bool = False,
                          output_path: Optional[str] = None) -> BurpeeResult:
        """
        Internal method to process keypoints through the pipeline.
        """
        T, V, C = keypoints.shape

        # Stage 2: Preprocess keypoints
        joint_data = self.preprocessor.transform_to_model_format(
            keypoints,
            modality=SkeletonModality.JOINT
        )
        bone_data = self.preprocessor.transform_to_model_format(
            keypoints,
            modality=SkeletonModality.BONE
        )

        # Stage 3: Action recognition
        predictions = []
        confidences = []
        frame_indices = []

        if sliding_window and T > window_size:
            # Sliding window inference
            from .action_recognizer import SlidingWindowRecognizer

            if not isinstance(self.action_recognizer, SlidingWindowRecognizer):
                # Wrap in sliding window recognizer
                sw_recognizer = SlidingWindowRecognizer(
                    window_size=window_size,
                    stride=min(window_size // 2, 10),
                    config_path=self.action_recognizer.config_path,
                    checkpoint_path=self.action_recognizer.checkpoint_path,
                    device=self.action_recognizer.device,
                    label_map=self.action_recognizer.label_map,
                )
            else:
                sw_recognizer = self.action_recognizer

            preds, details = sw_recognizer.predict_sequence(
                joint_data,
                return_per_window=True
            )

            # Aggregate predictions
            for detail in details:
                predictions.append(detail["label"])
                confidences.append(float(detail["scores"].max()))
                start, end = detail["position"]
                frame_indices.extend(range(start, end))

        else:
            # Single prediction for entire sequence
            pred_label, scores = self.action_recognizer.predict(
                joint_data,
                return_scores=True
            )

            # Replicate for all frames
            predictions = [pred_label] * T
            confidences = [float(scores.max())] * T
            frame_indices = list(range(T))

        # Stage 4: State machine validation
        state_machine = self.state_machine_class()
        from .state_machine import map_prediction_to_state

        states = []
        state_transitions = []

        for i, (pred, conf) in enumerate(zip(predictions, confidences)):
            if frame_indices and i < len(frame_indices):
                frame_idx = frame_indices[i]
            else:
                frame_idx = i

            mapped_state = map_prediction_to_state(pred, conf)
            actual_state = state_machine.update(mapped_state, conf)

            states.append(actual_state.value)

            # Record state transitions
            if actual_state != state_machine.previous_state:
                state_transitions.append({
                    "frame": frame_idx,
                    "from": state_machine.previous_state.value,
                    "to": actual_state.value,
                    "confidence": conf,
                })

        # Detect issues
        from .state_machine import StateValidator
        issues = StateValidator.detect_issues(state_machine)

        # Compile results
        result = BurpeeResult(
            predictions=predictions,
            confidences=confidences,
            states=states,
            state_transitions=state_transitions,
            completed_reps=state_machine.completed_reps,
            incomplete_reps=state_machine.incomplete_reps,
            quality_score=state_machine.get_quality_score(),
            smoothness=np.mean(state_machine._smoothness_scores) if state_machine._smoothness_scores else 0.0,
            consistency=np.mean(state_machine._consistency_scores) if state_machine._consistency_scores else 0.0,
            frame_indices=frame_indices if frame_indices else list(range(T)),
            fps=fps,
            issues=issues,
        )

        # Generate visualization if requested
        if visualize:
            self._generate_visualization(
                keypoints,
                result,
                output_path or "output.mp4"
            )

        return result

    def _generate_visualization(self,
                               keypoints: np.ndarray,
                               result: BurpeeResult,
                               output_path: str):
        """Generate visualization video."""
        if not self.enable_visualization:
            return

        try:
            from .video_visualizer import VideoVisualizer, VisualizationConfig, OverlayStyle
            import cv2

            # Get video dimensions from keypoints
            T, V, C = keypoints.shape

            # Create visualizer
            visualizer = VideoVisualizer(config=VisualizationConfig(
                overlay_style=OverlayStyle.STANDARD
            ))

            # Create frame images
            frames = []
            state_machine_reps = 0
            state_history = []

            for t in range(T):
                # Create blank frame
                frame = np.zeros((480, 640, 3), dtype=np.uint8)

                # Get current state
                state = result.states[t] if t < len(result.states) else "unknown"
                conf = result.confidences[t] if t < len(result.confidences) else 1.0

                # Track reps for display
                if state == "complete":
                    state_machine_reps += 1

                state_history.append(state)

                # Visualize frame
                frame = visualizer.visualize_frame(
                    frame,
                    keypoints[t],
                    state,
                    confidence=conf,
                    reps=state_machine_reps,
                    frame_number=t,
                    total_frames=T
                )

                frames.append(frame)

            # Write video
            if frames:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                h, w = frames[0].shape[:2]
                out = cv2.VideoWriter(output_path, fourcc, result.fps or 30, (w, h))

                for frame in frames:
                    out.write(frame)

                out.release()

        except ImportError:
            warnings.warn("Visualization not available")

    def predict_stream(self,
                      frame: np.ndarray,
                      person_id: int = 0) -> Optional[Dict]:
        """
        Process a single frame for streaming inference.

        Args:
            frame: Input frame
            person_id: Which person to track

        Returns:
            Prediction dict if buffer is full, None otherwise
        """
        # Extract keypoints
        keypoints = self.skeleton_extractor.extract_from_image(frame, person_id)

        if keypoints is None:
            return None

        # Add to streaming buffer
        if not hasattr(self, '_streaming_preprocessor'):
            from .skeleton_preprocessor import StreamingPreprocessor
            self._streaming_preprocessor = StreamingPreprocessor(window_size=30)

        preprocessed = self._streaming_preprocessor.add_frame(keypoints)

        if preprocessed is not None:
            # Make prediction
            pred_label, scores = self.action_recognizer.predict(
                preprocessed,
                return_scores=True
            )

            return {
                "prediction": pred_label,
                "confidence": float(scores.max()),
                "scores": scores.tolist(),
            }

        return None

    def reset_stream(self):
        """Reset streaming buffer."""
        if hasattr(self, '_streaming_preprocessor'):
            self._streaming_preprocessor.reset()


def draw_skeleton_on_frame(frame: np.ndarray,
                           keypoints: np.ndarray,
                           label: str = "",
                           confidence: float = 1.0) -> np.ndarray:
    """
    Draw skeleton keypoints and connections on a frame.

    Args:
        frame: Input frame (H, W, 3)
        keypoints: Keypoints array (V, 2) or (V, 3)
        label: Label to display
        confidence: Confidence score to display

    Returns:
        Frame with skeleton drawn
    """
    import cv2

    result = frame.copy()

    if keypoints.ndim != 2 or keypoints.shape[0] < 17:
        return result

    # COCO skeleton connections
    skeleton_links = [
        (0, 1), (0, 2), (1, 3), (2, 4),
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    ]

    # Draw connections
    for src, dst in skeleton_links:
        if src < keypoints.shape[0] and dst < keypoints.shape[0]:
            pt1 = keypoints[src, :2].astype(int)
            pt2 = keypoints[dst, :2].astype(int)

            # Check if points are valid (non-zero)
            if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                cv2.line(result, tuple(pt1), tuple(pt2), (0, 255, 0), 2)

    # Draw keypoints
    for i, kp in enumerate(keypoints):
        if kp[0] > 0 and kp[1] > 0:
            pt = kp[:2].astype(int)
            cv2.circle(result, tuple(pt), 4, (0, 0, 255), -1)

    # Draw label
    if label:
        text = f"{label}"
        if confidence < 1.0:
            text += f" ({confidence:.2f})"

        cv2.putText(result, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    return result


class RealtimeBurpeeTracker:
    """
    Real-time burpee exercise tracker using webcam.

    Tracks burpee repetitions and provides live feedback.
    """

    def __init__(self,
                 pipeline: BurpeeInferencePipeline,
                 camera_id: int = 0,
                 display: bool = True):
        """
        Initialize real-time tracker.

        Args:
            pipeline: BurpeeInferencePipeline instance
            camera_id: Camera device ID
            display: Whether to display output
        """
        self.pipeline = pipeline
        self.camera_id = camera_id
        self.display = display

        # State
        self._running = False
        self._reps = 0
        self._current_state = "standing"
        self._state_machine = None

    def start(self):
        """Start real-time tracking."""
        import cv2

        self._running = True
        self._state_machine = self.pipeline.state_machine_class()

        cap = cv2.VideoCapture(self.camera_id)

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.camera_id}")

        print("Starting real-time burpee tracking. Press 'q' to quit.")

        while self._running:
            ret, frame = cap.read()

            if not ret:
                break

            # Process frame
            result = self.pipeline.predict_stream(frame)

            # Draw results
            if result:
                self._current_state = result["prediction"]

            # Draw overlay
            cv2.putText(frame, f"State: {self._current_state}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Reps: {self._state_machine.completed_reps}",
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if self.display:
                cv2.imshow("Burpee Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self._running = False

        cap.release()
        if self.display:
            cv2.destroyAllWindows()

        print(f"Session complete. Total reps: {self._state_machine.completed_reps}")

    def stop(self):
        """Stop tracking."""
        self._running = False


def create_pipeline(model_type: str = "agcn",
                   device: str = "cpu",
                   config_path: Optional[str] = None,
                   checkpoint_path: Optional[str] = None) -> BurpeeInferencePipeline:
    """
    Factory function to create a burpee inference pipeline.

    Args:
        model_type: Type of action model ("agcn", "stgcn", "2s-agcn")
        device: Device to run on ("cpu" or "cuda")
        config_path: Path to model config (auto-selected if None)
        checkpoint_path: Path to model checkpoint (auto-selected if None)

    Returns:
        Configured BurpeeInferencePipeline
    """
    from .action_recognizer import ActionRecognizer, DummyActionRecognizer
    from .skeleton_extractor import SkeletonExtractor, DummySkeletonExtractor
    from .skeleton_preprocessor import SkeletonPreprocessor, SkeletonModality
    from .state_machine import BurpeeStateMachine

    # Check if using dummy models (for testing)
    use_dummy = config_path is None and checkpoint_path is None

    if use_dummy:
        skeleton_extractor = DummySkeletonExtractor()
        action_recognizer = DummyActionRecognizer()
    else:
        skeleton_extractor = SkeletonExtractor(
            detection_config=None,
            detection_checkpoint=None,
            pose_config=None,
            pose_checkpoint=None,
            device=device
        )

        action_recognizer = ActionRecognizer(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device=device
        )

    preprocessor = SkeletonPreprocessor(
        num_joints=17,
        in_channels=2,
        max_frames=300,
        modalities=[SkeletonModality.JOINT, SkeletonModality.BONE]
    )

    pipeline = BurpeeInferencePipeline(
        skeleton_extractor=skeleton_extractor,
        action_recognizer=action_recognizer,
        state_machine=BurpeeStateMachine,
        preprocessor=preprocessor,
        enable_visualization=True
    )

    return pipeline
