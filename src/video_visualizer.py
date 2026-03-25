"""
Video Visualizer Module for Burpee Action Recognition

This module provides comprehensive visualization capabilities for burpee exercise analysis:
- Skeleton drawing with state-specific colors
- Action state labels with confidence scores
- Repetition counter and quality metrics
- Timeline visualization of state history
- Annotated video generation with multiple overlay styles

Output: High-quality MP4 videos with all analysis results overlaid
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import cv2
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

# State colors for burpee phases
STATE_COLORS = {
    "standing": (0, 255, 0),
    "squat": (255, 255, 0),
    "plank_down": (255, 128, 0),
    "plank_up": (255, 0, 0),
    "jump_forward": (0, 0, 255),
    "stand_up": (128, 0, 255),
    "complete": (0, 255, 255),
}

# COCO skeleton connections
COCO_SKELETON_LINKS = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


class OverlayStyle(Enum):
    """Different overlay styles for visualization."""
    MINIMAL = "minimal"      # Simple skeleton + state label
    STANDARD = "standard"    # Skeleton + state + reps + confidence
    DETAILED = "detailed"    # Everything + quality + timeline
    PROFESSIONAL = "professional"  # Professional style with formatted boxes


@dataclass
class VisualizationConfig:
    """Configuration for video visualization."""
    overlay_style: OverlayStyle = OverlayStyle.STANDARD
    show_skeleton: bool = True
    show_state: bool = True
    show_reps: bool = True
    show_confidence: bool = True
    show_quality: bool = False
    show_timeline: bool = False
    show_frame_number: bool = True

    # Display settings
    font_scale: float = 0.8
    line_thickness: int = 2
    point_radius: int = 4

    # Position settings
    state_position: Tuple[int, int] = (10, 30)
    reps_position: Tuple[int, int] = (10, 70)
    quality_position: Tuple[int, int] = (10, 110)

    # Colors
    text_color: Tuple[int, int, int] = (255, 255, 255)
    bg_color: Tuple[int, int, int] = (0, 0, 0)
    bg_alpha: float = 0.6


class VideoVisualizer:
    """
    Comprehensive video visualizer for burpee action recognition.

    Features:
    - Multi-style overlay rendering
    - State-specific skeleton coloring
    - Dynamic metrics display
    - Timeline visualization
    - High-quality video output
    """

    # Format strings for different display styles
    STATE_LABEL_FORMAT = "{state}"
    STATE_WITH_CONF_FORMAT = "{state} ({conf:.2f})"
    REPS_FORMAT = "Reps: {reps}"
    QUALITY_FORMAT = "Quality: {quality:.2f}"
    FRAME_FORMAT = "Frame: {frame}/{total}"

    def __init__(self,
                 config: Optional[VisualizationConfig] = None,
                 output_size: Optional[Tuple[int, int]] = None):
        """
        Initialize the video visualizer.

        Args:
            config: Visualization configuration
            output_size: Output video size (width, height). If None, uses input size.
        """
        self.config = config or VisualizationConfig()
        self.output_size = output_size

    def visualize_frame(self,
                       frame: np.ndarray,
                       keypoints: np.ndarray,
                       state: str,
                       confidence: float = 1.0,
                       reps: int = 0,
                       quality: float = 0.0,
                       frame_number: int = 0,
                       total_frames: int = 0,
                       state_history: Optional[List[str]] = None) -> np.ndarray:
        """
        Visualize a single frame with all overlays.

        Args:
            frame: Input frame (H, W, 3)
            keypoints: Keypoints array (V, 2) or (V, 3)
            state: Current burpee state
            confidence: Prediction confidence
            reps: Number of completed reps
            quality: Quality score (0-1)
            frame_number: Current frame index
            total_frames: Total number of frames
            state_history: List of past states for timeline

        Returns:
            Annotated frame
        """
        result = frame.copy()

        # Resize if output size is specified
        if self.output_size is not None:
            result = cv2.resize(result, self.output_size)

        # Draw skeleton
        if self.config.show_skeleton:
            result = self._draw_skeleton(result, keypoints, state)

        # Draw overlays based on style
        if self.config.overlay_style == OverlayStyle.MINIMAL:
            result = self._draw_minimal_overlay(result, state, confidence)
        elif self.config.overlay_style == OverlayStyle.STANDARD:
            result = self._draw_standard_overlay(result, state, confidence, reps)
        elif self.config.overlay_style == OverlayStyle.DETAILED:
            result = self._draw_detailed_overlay(
                result, state, confidence, reps, quality,
                frame_number, total_frames, state_history
            )
        elif self.config.overlay_style == OverlayStyle.PROFESSIONAL:
            result = self._draw_professional_overlay(
                result, state, confidence, reps, quality,
                frame_number, total_frames
            )

        return result

    def _draw_skeleton(self,
                      frame: np.ndarray,
                      keypoints: np.ndarray,
                      state: str) -> np.ndarray:
        """Draw skeleton with state-specific coloring."""
        color = STATE_COLORS.get(state, (255, 255, 255))

        if keypoints.ndim != 2:
            return frame

        V = keypoints.shape[0]
        has_confidence = keypoints.shape[1] >= 3

        # Filter by confidence
        valid_mask = np.ones(V, dtype=bool)
        if has_confidence:
            valid_mask = keypoints[:, 2] > 0.3

        result = frame.copy()

        # Draw connections
        for src, dst in COCO_SKELETON_LINKS:
            if src < V and dst < V and valid_mask[src] and valid_mask[dst]:
                pt1 = keypoints[src, :2].astype(int)
                pt2 = keypoints[dst, :2].astype(int)

                if (pt1[0] > 0 and pt1[1] > 0 and
                    pt2[0] > 0 and pt2[1] > 0):
                    cv2.line(result, tuple(pt1), tuple(pt2),
                            color, self.config.line_thickness)

        # Draw keypoints
        for i, kp in enumerate(keypoints):
            if not valid_mask[i]:
                continue
            if kp[0] > 0 and kp[1] > 0:
                pt = kp[:2].astype(int)
                cv2.circle(result, tuple(pt),
                          self.config.point_radius, color, -1)

        return result

    def _draw_minimal_overlay(self,
                             frame: np.ndarray,
                             state: str,
                             confidence: float) -> np.ndarray:
        """Draw minimal overlay (state only)."""
        if not self.config.show_state:
            return frame

        text = self._format_state_label(state, confidence)
        return self._draw_text_box(frame, text, self.config.state_position)

    def _draw_standard_overlay(self,
                               frame: np.ndarray,
                               state: str,
                               confidence: float,
                               reps: int) -> np.ndarray:
        """Draw standard overlay (state + reps)."""
        result = frame.copy()

        if self.config.show_state:
            text = self._format_state_label(state, confidence)
            result = self._draw_text_box(result, text, self.config.state_position)

        if self.config.show_reps:
            text = self.REPS_FORMAT.format(reps=reps)
            result = self._draw_text_box(result, text, self.config.reps_position)

        return result

    def _draw_detailed_overlay(self,
                               frame: np.ndarray,
                               state: str,
                               confidence: float,
                               reps: int,
                               quality: float,
                               frame_number: int,
                               total_frames: int,
                               state_history: Optional[List[str]]) -> np.ndarray:
        """Draw detailed overlay with all metrics."""
        result = self._draw_standard_overlay(frame, state, confidence, reps)

        # Quality score
        if self.config.show_quality and quality > 0:
            text = self.QUALITY_FORMAT.format(quality=quality)
            result = self._draw_text_box(result, text, self.config.quality_position)

        # Frame number
        if self.config.show_frame_number and total_frames > 0:
            text = self.FRAME_FORMAT.format(frame=frame_number, total=total_frames)
            y_pos = frame.shape[0] - 30
            result = self._draw_text_box(result, text, (10, y_pos), small=True)

        # Timeline
        if self.config.show_timeline and state_history:
            result = self._draw_mini_timeline(result, state_history)

        return result

    def _draw_professional_overlay(self,
                                   frame: np.ndarray,
                                   state: str,
                                   confidence: float,
                                   reps: int,
                                   quality: float,
                                   frame_number: int,
                                   total_frames: int) -> np.ndarray:
        """Draw professional-style overlay with formatted boxes."""
        h, w = frame.shape[:2]
        result = frame.copy()

        # Create semi-transparent side panel
        panel_width = 250
        panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)  # Dark gray background

        # Add header
        cv2.rectangle(panel, (0, 0), (panel_width, 60), (0, 100, 200), -1)
        cv2.putText(panel, "BURPEE ANALYZER", (20, 40),
                   cv2.FONT_HERSHEY_BOLD, 0.8, (255, 255, 255), 2)

        y_offset = 100

        # State
        color = STATE_COLORS.get(state, (255, 255, 255))
        state_text = self._format_state_label(state, confidence)
        cv2.putText(panel, "STATE:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        y_offset += 30
        cv2.putText(panel, state_text.upper(), (20, y_offset),
                   cv2.FONT_HERSHEY_BOLD, 1.0, color, 2)
        y_offset += 50

        # Reps
        cv2.putText(panel, "COMPLETED REPS:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        y_offset += 30
        cv2.putText(panel, str(reps), (20, y_offset),
                   cv2.FONT_HERSHEY_BOLD, 1.5, (0, 255, 0), 2)
        y_offset += 50

        # Quality
        if quality > 0:
            cv2.putText(panel, "QUALITY SCORE:", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y_offset += 30
            qual_color = (0, 255, 0) if quality > 0.8 else (255, 255, 0) if quality > 0.6 else (0, 0, 255)
            cv2.putText(panel, f"{quality:.2f}", (20, y_offset),
                       cv2.FONT_HERSHEY_BOLD, 1.2, qual_color, 2)
            y_offset += 50

        # Frame counter
        if total_frames > 0:
            progress = frame_number / max(total_frames, 1) * 100
            cv2.putText(panel, f"PROGRESS: {progress:.1f}%", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y_offset += 30
            # Progress bar
            bar_width = 210
            bar_height = 10
            cv2.rectangle(panel, (20, y_offset),
                         (20 + bar_width, y_offset + bar_height), (50, 50, 50), -1)
            cv2.rectangle(panel, (20, y_offset),
                         (20 + int(bar_width * progress / 100), y_offset + bar_height),
                         (0, 100, 200), -1)

        # Blend panel with original frame
        x_offset = w - panel_width
        result[:, x_offset:] = panel

        # Add border line
        cv2.line(result, (x_offset, 0), (x_offset, h), (0, 100, 200), 2)

        return result

    def _format_state_label(self, state: str, confidence: float) -> str:
        """Format state label with optional confidence."""
        if self.config.show_confidence and confidence < 1.0:
            return self.STATE_WITH_CONF_FORMAT.format(
                state=state.replace("_", " ").title(),
                conf=confidence
            )
        return self.STATE_LABEL_FORMAT.format(
            state=state.replace("_", " ").title()
        )

    def _draw_text_box(self,
                       frame: np.ndarray,
                       text: str,
                       position: Tuple[int, int],
                       small: bool = False) -> np.ndarray:
        """Draw text with background box."""
        result = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = self.config.font_scale * (0.7 if small else 1.0)
        thickness = 1 if small else 2

        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        # Draw background
        x, y = position
        padding = 5
        bg_top_left = (x - padding, y - text_h - padding)
        bg_bottom_right = (x + text_w + padding, y + baseline + padding)

        # Create semi-transparent overlay
        overlay = result.copy()
        cv2.rectangle(overlay, bg_top_left, bg_bottom_right,
                     self.config.bg_color, -1)
        cv2.addWeighted(overlay, self.config.bg_alpha, result,
                       1 - self.config.bg_alpha, 0, result)

        # Draw text
        cv2.putText(result, text, position, font, scale,
                   self.config.text_color, thickness)

        return result

    def _draw_mini_timeline(self,
                           frame: np.ndarray,
                           state_history: List[str]) -> np.ndarray:
        """Draw a compact timeline at the bottom of the frame."""
        h, w = frame.shape[:2]
        timeline_height = 20
        margin = 10
        y = h - timeline_height - margin
        available_width = w - 2 * margin

        if not state_history:
            return frame

        # Create timeline
        history_window = state_history[-min(len(state_history), 100):]
        bar_width = available_width / len(history_window)

        for i, state in enumerate(history_window):
            color = STATE_COLORS.get(state, (128, 128, 128))
            x = int(margin + i * bar_width)
            x_end = int(margin + (i + 1) * bar_width)

            cv2.rectangle(frame,
                         (x, y),
                         (x_end, y + timeline_height),
                         color, -1)

        # Add border
        cv2.rectangle(frame,
                     (margin, y),
                     (w - margin, y + timeline_height),
                     (255, 255, 255), 1)

        return frame


def create_annotated_video(video_path: str,
                           keypoints: np.ndarray,
                           states: List[str],
                           confidences: List[float],
                           output_path: str,
                           config: Optional[VisualizationConfig] = None,
                           fps: float = 30.0) -> bool:
    """
    Create an annotated video from keypoints and states.

    Args:
        video_path: Path to original video (for background)
        keypoints: Keypoints array (T, V, C)
        states: List of state labels
        confidences: List of confidence scores
        output_path: Path for output video
        config: Visualization configuration
        fps: Video FPS

    Returns:
        True if successful
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Warning: Cannot open video {video_path}, creating blank background")
        frames = None
    else:
        # Read all frames
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

    T, V, C = keypoints.shape

    visualizer = VideoVisualizer(config=config)

    output_frames = []
    state_machine_reps = 0
    state_history = []

    for t in range(T):
        # Get or create frame
        if frames and t < len(frames):
            frame = frames[t]
        else:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Get current state and confidence
        state = states[t] if t < len(states) else "unknown"
        conf = confidences[t] if t < len(confidences) else 1.0

        # Track reps for display
        if state == "complete":
            state_machine_reps += 1

        state_history.append(state)

        # Visualize frame
        annotated = visualizer.visualize_frame(
            frame,
            keypoints[t],
            state,
            confidence=conf,
            reps=state_machine_reps,
            quality=0.0,  # Can be computed from states
            frame_number=t,
            total_frames=T,
            state_history=state_history
        )

        output_frames.append(annotated)

    # Write video
    return create_video_from_frames(output_frames, output_path, fps)


def create_side_by_side_comparison(original_path: str,
                                  keypoints: np.ndarray,
                                  states: List[str],
                                  output_path: str,
                                  fps: float = 30.0) -> bool:
    """
    Create a side-by-side comparison video.

    Args:
        original_path: Path to original video
        keypoints: Keypoints array (T, V, C)
        states: List of state labels
        output_path: Path for output video
        fps: Video FPS

    Returns:
        True if successful
    """
    cap = cv2.VideoCapture(original_path)

    if not cap.isOpened():
        print(f"Error: Cannot open video {original_path}")
        return False

    # Read frames
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return False

    T = keypoints.shape[0]
    visualizer = VideoVisualizer()

    output_frames = []

    for t in range(min(T, len(frames))):
        original = frames[t]

        # Create annotated version
        annotated = visualizer.visualize_frame(
            original.copy(),
            keypoints[t],
            states[t] if t < len(states) else "unknown"
        )

        # Resize to same height
        h = original.shape[0]
        w = original.shape[1]

        annotated = cv2.resize(annotated, (w, h))

        # Concatenate side by side
        combined = np.hstack([original, annotated])

        # Add divider line
        cv2.line(combined, (w, 0), (w, h), (255, 255, 255), 2)

        # Add labels
        cv2.putText(combined, "ORIGINAL", (20, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined, "ANNOTATED", (w + 20, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        output_frames.append(combined)

    return create_video_from_frames(output_frames, output_path, fps)


class RealtimeVisualizer:
    """
    Visualizer optimized for real-time webcam display.

    Features:
    - Lightweight rendering
    - Smooth updates
    - FPS counter
    - Keyboard shortcuts
    """

    def __init__(self):
        """Initialize real-time visualizer."""
        self.config = VisualizationConfig(
            overlay_style=OverlayStyle.STANDARD,
            show_timeline=False
        )
        self.visualizer = VideoVisualizer(config=self.config)
        self._frame_times = []
        self._last_fps_update = 0
        self._fps = 0

    def visualize_frame(self,
                       frame: np.ndarray,
                       keypoints: np.ndarray,
                       state: str,
                       reps: int = 0,
                       confidence: float = 1.0) -> np.ndarray:
        """
        Visualize a single frame for real-time display.

        Args:
            frame: Input frame
            keypoints: Keypoints array
            state: Current state
            reps: Completed reps
            confidence: Confidence score

        Returns:
            Annotated frame with FPS overlay
        """
        import time

        # Calculate FPS
        current_time = time.time()
        self._frame_times.append(current_time)

        # Keep only recent frames
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)

        # Update FPS every second
        if current_time - self._last_fps_update > 1.0:
            if len(self._frame_times) > 1:
                time_span = self._frame_times[-1] - self._frame_times[0]
                self._fps = (len(self._frame_times) - 1) / max(time_span, 0.001)
            self._last_fps_update = current_time

        # Visualize frame
        result = self.visualizer.visualize_frame(
            frame, keypoints, state, confidence, reps
        )

        # Add FPS counter
        cv2.putText(result, f"FPS: {self._fps:.1f}", (result.shape[1] - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return result

    def reset(self):
        """Reset FPS tracking."""
        self._frame_times = []
        self._fps = 0
        self._last_fps_update = 0


def create_video_from_frames(frames: List[np.ndarray],
                            output_path: str,
                            fps: float = 30.0,
                            codec: str = 'mp4v') -> bool:
    """
    Create a video file from a list of frames.

    Args:
        frames: List of numpy arrays (H, W, 3)
        output_path: Path for output video file
        fps: Frames per second
        codec: FourCC codec code (e.g., 'mp4v', 'avc1', 'XVID')

    Returns:
        True if successful, False otherwise
    """
    if not frames:
        return False

    # Get dimensions from first frame
    h, w = frames[0].shape[:2]

    # Create output directory if needed
    output_path = str(output_path)
    output_dir = str(Path(output_path).parent)
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    if not writer.isOpened():
        print(f"Error: Could not open video writer for {output_path}")
        return False

    # Write frames
    for frame in frames:
        writer.write(frame)

    writer.release()
    return True
