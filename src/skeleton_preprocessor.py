"""
Skeleton Preprocessing Module

This module handles preprocessing of skeleton keypoint data for action recognition.
Features include:
- Coordinate normalization (hip-centered)
- Sequence padding and truncation
- Multi-modal data transformation (joint, bone, motion)
- Data format conversion
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Union
from enum import Enum
import warnings


class SkeletonModality(Enum):
    """Supported skeleton data modalities."""
    JOINT = "joint"      # Original joint coordinates
    BONE = "bone"        # Bone vectors (relative positions)
    MOTION = "motion"    # Motion vectors (temporal differences)


class DataFormat(Enum):
    """Supported data formats."""
    MMPose = "mmpose"    # MMPose format (x, y, score)
    COCO = "coco"        # COCO format (x, y)
    OPENPOSE = "openpose"  # OpenPose format


class SkeletonPreprocessor:
    """
    Preprocessor for skeleton keypoint data.

    Handles various preprocessing tasks required for action recognition models:
    - Normalization to person-centered coordinates
    - Scale normalization
    - Temporal sequence handling
    - Multi-modal data generation
    """

    # COCO 17 keypoints format
    COCO_KEYPOINTS = [
        "nose",           # 0
        "left_eye",       # 1
        "right_eye",      # 2
        "left_ear",       # 3
        "right_ear",      # 4
        "left_shoulder",  # 5
        "right_shoulder", # 6
        "left_elbow",     # 7
        "right_elbow",    # 8
        "left_wrist",     # 9
        "right_wrist",    # 10
        "left_hip",       # 11
        "right_hip",      # 12
        "left_knee",      # 13
        "right_knee",     # 14
        "left_ankle",     # 15
        "right_ankle",    # 16
    ]

    # COCO skeleton connections for visualization
    SKELETON_LINKS = [
        (0, 1), (0, 2), (1, 3), (2, 4),      # Head
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
        (5, 11), (6, 12), (11, 12),         # Torso
        (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
    ]

    # Important joint indices for burpee detection
    HIP_LEFT = 11
    HIP_RIGHT = 12
    SHOULDER_LEFT = 5
    SHOULDER_RIGHT = 6
    KNEE_LEFT = 13
    KNEE_RIGHT = 14
    ANKLE_LEFT = 15
    ANKLE_RIGHT = 16

    def __init__(self,
                 num_joints: int = 17,
                 in_channels: int = 2,
                 max_frames: int = 300,
                 modalities: List[SkeletonModality] = None):
        """
        Initialize the preprocessor.

        Args:
            num_joints: Number of keypoints (17 for COCO format)
            in_channels: Number of input channels (2 for 2D, 3 for 3D)
            max_frames: Maximum number of frames in a sequence
            modalities: List of modalities to compute
        """
        self.num_joints = num_joints
        self.in_channels = in_channels
        self.max_frames = max_frames
        self.modalities = modalities or [SkeletonModality.JOINT]

    def normalize_coordinates(self,
                             keypoints: np.ndarray,
                             center_type: str = "hip") -> np.ndarray:
        """
        Normalize keypoint coordinates to be person-centered.

        Args:
            keypoints: Array of shape (T, V, C) or (V, C)
                where T=num_frames, V=num_joints, C=channels (x, y, [score])
            center_type: How to center the coordinates
                - "hip": Use hip center (average of left and right hip)
                - "torso": Use torso center (average of hips and shoulders)
                - "bbox": Use bounding box center

        Returns:
            Normalized keypoints of same shape as input
        """
        # Handle both (T, V, C) and (V, C) inputs
        is_sequence = keypoints.ndim == 3
        if not is_sequence:
            keypoints = keypoints[np.newaxis, ...]

        T, V, C = keypoints.shape

        # Extract x, y coordinates (ignore score if present)
        coords = keypoints[..., :2].copy()

        # Compute center point for each frame
        if center_type == "hip":
            center = self._get_hip_center(coords)
        elif center_type == "torso":
            center = self._get_torso_center(coords)
        elif center_type == "bbox":
            center = self._get_bbox_center(coords)
        else:
            raise ValueError(f"Unknown center_type: {center_type}")

        # Subtract center from all keypoints
        normalized = coords - center[:, np.newaxis, :]

        # Preserve score channel if present
        if C > 2:
            normalized = np.concatenate([normalized, keypoints[..., 2:]], axis=-1)

        if not is_sequence:
            normalized = normalized[0]

        return normalized

    def _get_hip_center(self, coords: np.ndarray) -> np.ndarray:
        """Get hip center point (average of left and right hip)."""
        T = coords.shape[0]
        hip_left = coords[:, self.HIP_LEFT]
        hip_right = coords[:, self.HIP_RIGHT]
        return (hip_left + hip_right) / 2.0

    def _get_torso_center(self, coords: np.ndarray) -> np.ndarray:
        """Get torso center (average of shoulders and hips)."""
        T = coords.shape[0]

        shoulder_left = coords[:, self.SHOULDER_LEFT]
        shoulder_right = coords[:, self.SHOULDER_RIGHT]
        hip_left = coords[:, self.HIP_LEFT]
        hip_right = coords[:, self.HIP_RIGHT]

        shoulder_center = (shoulder_left + shoulder_right) / 2.0
        hip_center = (hip_left + hip_right) / 2.0

        return (shoulder_center + hip_center) / 2.0

    def _get_bbox_center(self, coords: np.ndarray) -> np.ndarray:
        """Get bounding box center."""
        # Find valid keypoints (not zero/invalid)
        T, V = coords.shape[:2]

        centers = []
        for t in range(T):
            valid = coords[t].sum(axis=-1) != 0
            if valid.any():
                valid_coords = coords[t][valid]
                min_pt = valid_coords.min(axis=0)
                max_pt = valid_coords.max(axis=0)
                center = (min_pt + max_pt) / 2.0
            else:
                center = np.zeros(2)
            centers.append(center)

        return np.array(centers)

    def normalize_scale(self,
                       keypoints: np.ndarray,
                       scale_factor: float = 1.0) -> np.ndarray:
        """
        Normalize keypoint scale.

        Args:
            keypoints: Array of shape (T, V, C) or (V, C)
            scale_factor: Scaling factor (1/height typically)

        Returns:
            Scaled keypoints
        """
        is_sequence = keypoints.ndim == 3
        if not is_sequence:
            keypoints = keypoints[np.newaxis, ...]

        scaled = keypoints.copy()
        scaled[..., :2] *= scale_factor

        if not is_sequence:
            scaled = scaled[0]

        return scaled

    def compute_bone_data(self, keypoints: np.ndarray) -> np.ndarray:
        """
        Compute bone vectors from joint positions.

        Bones represent the directional vectors between connected joints.

        Args:
            keypoints: Array of shape (T, V, C) where T=num_frames, V=num_joints, C=channels

        Returns:
            Bone data of shape (T, V, C) - each joint stores the vector to its connected joint
        """
        is_sequence = keypoints.ndim == 3
        if not is_sequence:
            keypoints = keypoints[np.newaxis, ...]

        T, V, C = keypoints.shape
        bones = np.zeros_like(keypoints)

        # Define bone connections (src -> dst)
        # Using symmetric connections for COCO format
        bone_connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),      # Head
            (5, 7), (7, 9), (6, 8), (8, 10),     # Arms
            (5, 6), (5, 11), (6, 12), (11, 12),  # Torso
            (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
        ]

        # For each connection, compute bone vector
        for src, dst in bone_connections:
            if src < V and dst < V:
                # Vector from src to dst
                bones[:, src, :2] = keypoints[:, dst, :2] - keypoints[:, src, :2]
                if C > 2:
                    bones[:, src, 2] = keypoints[:, src, 2]  # Keep score

        if not is_sequence:
            bones = bones[0]

        return bones

    def compute_motion_data(self, keypoints: np.ndarray) -> np.ndarray:
        """
        Compute motion vectors (temporal differences).

        Args:
            keypoints: Array of shape (T, V, C) where T=num_frames, V=num_joints, C=channels

        Returns:
            Motion data of shape (T, V, C)
        """
        is_sequence = keypoints.ndim == 3
        if not is_sequence:
            keypoints = keypoints[np.newaxis, ...]

        T, V, C = keypoints.shape
        motion = np.zeros_like(keypoints)

        # First frame has no motion
        motion[0] = keypoints[0]

        # Compute difference from previous frame
        for t in range(1, T):
            motion[t, :, :2] = keypoints[t, :, :2] - keypoints[t-1, :, :2]
            if C > 2:
                motion[t, :, 2] = keypoints[t, :, 2]  # Keep score

        if not is_sequence:
            motion = motion[0]

        return motion

    def pad_sequence(self,
                    keypoints: np.ndarray,
                    target_length: Optional[int] = None) -> np.ndarray:
        """
        Pad or truncate sequence to target length.

        Args:
            keypoints: Array of shape (T, V, C)
            target_length: Target length (uses self.max_frames if None)

        Returns:
            Padded/truncated array of shape (target_length, V, C)
        """
        if keypoints.ndim != 3:
            raise ValueError(f"Expected 3D array, got shape {keypoints.shape}")

        T, V, C = keypoints.shape
        target = target_length or self.max_frames

        if T == target:
            return keypoints

        if T > target:
            # Truncate
            return keypoints[:target]

        # Pad with zeros at the end
        padded = np.zeros((target, V, C), dtype=keypoints.dtype)
        padded[:T] = keypoints

        return padded

    def pad_sequence_center(self,
                           keypoints: np.ndarray,
                           target_length: Optional[int] = None) -> np.ndarray:
        """
        Pad sequence by centering (padding on both ends).

        Useful for preserving temporal center of the action.

        Args:
            keypoints: Array of shape (T, V, C)
            target_length: Target length (uses self.max_frames if None)

        Returns:
            Padded array with original sequence centered
        """
        if keypoints.ndim != 3:
            raise ValueError(f"Expected 3D array, got shape {keypoints.shape}")

        T, V, C = keypoints.shape
        target = target_length or self.max_frames

        if T >= target:
            # Center and crop
            start = (T - target) // 2
            return keypoints[start:start + target]

        # Pad on both sides
        padding = target - T
        pad_left = padding // 2
        pad_right = padding - pad_left

        padded = np.zeros((target, V, C), dtype=keypoints.dtype)
        padded[pad_left:pad_left + T] = keypoints

        return padded

    def interpolate_missing(self,
                           keypoints: np.ndarray,
                           max_gap: int = 5) -> np.ndarray:
        """
        Interpolate missing keypoints.

        Missing keypoints are detected as all-zero entries.

        Args:
            keypoints: Array of shape (T, V, C)
            max_gap: Maximum gap size to interpolate

        Returns:
            Array with interpolated values
        """
        is_sequence = keypoints.ndim == 3
        if not is_sequence:
            keypoints = keypoints[np.newaxis, ...]

        T, V, C = keypoints.shape
        result = keypoints.copy()

        for v in range(V):
            for c in range(C):
                # Find valid (non-zero) indices
                valid_mask = result[:, v, c] != 0
                valid_indices = np.where(valid_mask)[0]

                if len(valid_indices) < 2:
                    continue

                # Interpolate gaps
                for i in range(len(valid_indices) - 1):
                    start = valid_indices[i]
                    end = valid_indices[i + 1]

                    if end - start > 1 and end - start <= max_gap:
                        # Linear interpolation
                        for t in range(start + 1, end):
                            alpha = (t - start) / (end - start)
                            result[t, v, c] = (
                                (1 - alpha) * result[start, v, c] +
                                alpha * result[end, v, c]
                            )

        if not is_sequence:
            result = result[0]

        return result

    def filter_by_confidence(self,
                            keypoints: np.ndarray,
                            threshold: float = 0.3) -> np.ndarray:
        """
        Filter keypoints by confidence score.

        Keypoints with confidence below threshold are set to zero.

        Args:
            keypoints: Array of shape (T, V, C) where C >= 3 and last channel is confidence
            threshold: Confidence threshold

        Returns:
            Filtered array
        """
        if keypoints.shape[-1] < 3:
            warnings.warn("No confidence channel found, returning input")
            return keypoints

        result = keypoints.copy()
        mask = result[..., 2] < threshold
        result[..., :2][mask] = 0

        return result

    def transform_to_model_format(self,
                                  keypoints: np.ndarray,
                                  modality: SkeletonModality = SkeletonModality.JOINT,
                                  normalize: bool = True,
                                  scale: bool = True) -> np.ndarray:
        """
        Apply full preprocessing pipeline for model input.

        Args:
            keypoints: Raw keypoints array of shape (T, V, C)
            modality: Which modality to output
            normalize: Whether to normalize coordinates
            scale: Whether to normalize scale

        Returns:
            Preprocessed array ready for model input
        """
        result = keypoints.copy()

        # Ensure we have coordinates
        if result.ndim != 3:
            raise ValueError(f"Expected 3D array (T, V, C), got shape {result.shape}")

        # Filter by confidence
        if result.shape[-1] >= 3:
            result = self.filter_by_confidence(result)

        # Normalize coordinates
        if normalize:
            result = self.normalize_coordinates(result, center_type="hip")

        # Compute modality-specific data
        if modality == SkeletonModality.BONE:
            result = self.compute_bone_data(result)
        elif modality == SkeletonModality.MOTION:
            result = self.compute_motion_data(result)

        # Normalize scale if requested
        if scale:
            # Estimate person height from keypoints
            height = self._estimate_height(result)
            if height > 0:
                result = self.normalize_scale(result, scale_factor=1.0 / height)

        # Pad/truncate to max frames
        result = self.pad_sequence(result)

        return result

    def _estimate_height(self, keypoints: np.ndarray) -> float:
        """
        Estimate person height from keypoints.

        Args:
            keypoints: Array of shape (T, V, C)

        Returns:
            Estimated height in pixels
        """
        # Use max vertical extent across all frames
        coords = keypoints[..., :2]

        # Find valid keypoints
        valid = coords.sum(axis=-1) != 0

        if not valid.any():
            return 1.0

        # Get min and max y values
        min_y = coords[valid].min(axis=0)[1]
        max_y = coords[valid].max(axis=0)[1]

        height = max_y - min_y

        return max(height, 1.0)  # Avoid division by zero

    def format_for_mmaction2(self,
                            keypoints: np.ndarray,
                            num_mpersons: int = 2) -> Dict[str, np.ndarray]:
        """
        Format keypoints for MMAction2 STGCN/AGCN models.

        MMAction2 expects specific format for skeleton-based models.

        Args:
            keypoints: Array of shape (T, V, C)
            num_mpersons: Maximum number of persons to support

        Returns:
            Dictionary with formatted data
        """
        # Ensure proper shape
        if keypoints.ndim != 3:
            raise ValueError(f"Expected 3D array, got shape {keypoints.shape}")

        T, V, C = keypoints.shape

        # MMAction2 format: (num_mpersons, num_frames, num_joints, num_channels)
        # We only have one person, so pad to num_mpersons
        formatted = np.zeros((num_mpersons, T, V, self.in_channels), dtype=np.float32)
        formatted[0] = keypoints[..., :self.in_channels]

        return {
            "keypoints": formatted,
        }

    def combine_modalities(self,
                          joint_data: np.ndarray,
                          bone_data: np.ndarray,
                          motion_data: np.ndarray) -> np.ndarray:
        """
        Combine multiple modalities into single array.

        Args:
            joint_data: Joint coordinates (T, V, C)
            bone_data: Bone vectors (T, V, C)
            motion_data: Motion vectors (T, V, C)

        Returns:
            Combined array (T, V, C*3)
        """
        T, V, C = joint_data.shape

        combined = np.concatenate([
            joint_data,
            bone_data,
            motion_data
        ], axis=-1)

        return combined

    def process_batch(self,
                     keypoints_list: List[np.ndarray],
                     modality: SkeletonModality = SkeletonModality.JOINT) -> np.ndarray:
        """
        Process a batch of keypoint sequences.

        Args:
            keypoints_list: List of keypoint arrays
            modality: Which modality to compute

        Returns:
            Batch array of shape (B, T, V, C)
        """
        processed = []

        for kp in keypoints_list:
            processed_single = self.transform_to_model_format(kp, modality=modality)
            processed.append(processed_single)

        return np.stack(processed, axis=0)


class StreamingPreprocessor(SkeletonPreprocessor):
    """
    Preprocessor for streaming/real-time processing.

    Maintains a sliding window of frames and processes incrementally.
    """

    def __init__(self,
                 window_size: int = 30,
                 **kwargs):
        """
        Initialize streaming preprocessor.

        Args:
            window_size: Number of frames in sliding window
            **kwargs: Arguments passed to SkeletonPreprocessor
        """
        super().__init__(max_frames=window_size, **kwargs)
        self.window_size = window_size
        self._buffer = []

    def add_frame(self, keypoints: np.ndarray) -> Optional[np.ndarray]:
        """
        Add a new frame to the buffer.

        Args:
            keypoints: Single frame keypoints of shape (V, C)

        Returns:
            Processed window if buffer is full, None otherwise
        """
        self._buffer.append(keypoints)

        # Maintain window size
        if len(self._buffer) > self.window_size:
            self._buffer.pop(0)

        # Return processed window when buffer has enough frames
        if len(self._buffer) >= self.window_size:
            window = np.stack(self._buffer, axis=0)
            return self.transform_to_model_format(window)

        return None

    def reset(self):
        """Clear the buffer."""
        self._buffer = []

    def get_buffer(self) -> np.ndarray:
        """
        Get current buffer contents.

        Returns:
            Buffer as array, or zeros if buffer is empty
        """
        if not self._buffer:
            return np.zeros((self.window_size, self.num_joints, self.in_channels))

        result = np.stack(self._buffer, axis=0)

        # Pad if needed
        if len(self._buffer) < self.window_size:
            padding = np.zeros((self.window_size - len(self._buffer),
                               self.num_joints, self.in_channels))
            result = np.concatenate([padding, result], axis=0)

        return result


def convert_mmpose_to_coco(mmpose_result: Dict) -> np.ndarray:
    """
    Convert MMPose output to COCO format array.

    Args:
        mmpose_result: Result dict from MMPose inference

    Returns:
        Keypoints array of shape (V, 3) where columns are [x, y, score]
    """
    if "keypoints" not in mmpose_result:
        raise ValueError("MMPose result missing 'keypoints' key")

    keypoints = np.array(mmpose_result["keypoints"])

    # MMPose returns (V, 3) with [x, y, score]
    # This is already COCO format
    return keypoints


def create_skeleton_graph(num_joints: int = 17) -> np.ndarray:
    """
    Create skeleton adjacency graph for STGCN/AGCN models.

    Args:
        num_joints: Number of joints

    Returns:
        Adjacency matrix or edge list
    """
    # COCO format skeleton links
    links = np.array([
        [0, 1], [0, 2], [1, 3], [2, 4],
        [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
        [5, 11], [6, 12], [11, 12],
        [11, 13], [13, 15], [12, 14], [14, 16],
    ])

    return links
