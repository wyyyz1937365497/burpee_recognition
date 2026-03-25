"""
Action Recognition Module (Fixed Version)

This module handles action recognition using MMAction2 models.
Supports skeleton-based models (STGCN, AGCN) with sliding window inference.

Fixed issues:
- Updated MMAction2 API imports for 1.x version
- Fixed inference_recognizer return value handling
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Callable
import warnings
from collections import deque


class ActionRecognizer:
    """
    Action recognizer using MMAction2 skeleton-based models.

    Supports:
    - STGCN (Spatio-Temporal Graph Convolutional Networks)
    - AGCN (Adaptive Graph Convolutional Networks)
    - Sliding window inference
    """

    def __init__(self,
                 config_path: Optional[str] = None,
                 checkpoint_path: Optional[str] = None,
                 device: str = "cpu",
                 label_map: Optional[Dict[int, str]] = None):
        """
        Initialize the action recognizer.

        Args:
            config_path: Path to MMAction2 config file
            checkpoint_path: Path to model checkpoint
            device: Device to run inference on ("cpu" or "cuda")
            label_map: Mapping from class indices to label names
        """
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.label_map = label_map or self._default_label_map()

        # Model instance (lazy loaded)
        self._model = None
        self._cfg = None

        # Default configs
        self._default_config = "configs/action/2s-agcn_burpee.py"

    def _default_label_map(self) -> Dict[int, str]:
        """Default label map for burpee action recognition."""
        return {
            0: "standing",
            1: "squat",
            2: "plank_down",
            3: "plank_up",
            4: "jump_forward",
            5: "stand_up",
            6: "complete",
        }

    def initialize_model(self):
        """Initialize the MMAction2 model."""
        if self._model is not None:
            return

        try:
            # Register all MMAction2 modules first
            from mmaction.utils import register_all_modules
            register_all_modules()
        except ImportError:
            pass  # May not be available in all versions

        try:
            # MMAction2 1.x API
            from mmaction.apis import init_recognizer
        except ImportError:
            try:
                # Fallback to mmaction2 package name
                from mmaction2.apis import init_recognizer
            except ImportError:
                raise ImportError(
                    "MMAction2 not installed. Install with: "
                    "pip install mmaction2"
                )

        config_path = self.config_path or self._default_config

        # MMAction2 1.x: init_recognizer returns only the model object
        self._model = init_recognizer(
            config_path,
            self.checkpoint_path,
            device=self.device
        )

        # Get config from model object
        self._cfg = self._model.cfg if hasattr(self._model, 'cfg') else None

        # Update label map from config if available
        if self._cfg is not None:
            if hasattr(self._cfg, 'classes'):
                self.label_map = {i: cls for i, cls in enumerate(self._cfg.classes)}
            elif hasattr(self._cfg, 'text_labels'):
                self.label_map = {i: str(cls) for i, cls in enumerate(self._cfg.text_labels)}

    def predict(self,
                keypoints: np.ndarray,
                return_scores: bool = False) -> Union[str, Tuple[str, np.ndarray]]:
        """
        Predict action from skeleton keypoints.

        Args:
            keypoints: Keypoints array of shape (T, V, C) or (M, T, V, C)
                where T=num_frames, V=num_joints, C=num_channels, M=num_persons
            return_scores: Whether to return full score array

        Returns:
            Predicted label, or (label, scores) tuple if return_scores=True
        """
        if self._model is None:
            self.initialize_model()

        # Convert to tensor
        import torch
        import torch.nn.functional as F

        original_shape = keypoints.shape

        # Convert numpy to tensor
        if isinstance(keypoints, np.ndarray):
            keypoint_tensor = torch.from_numpy(keypoints).float()
        else:
            keypoint_tensor = keypoints.float()

        # Move to device
        if self.device.startswith('cuda'):
            keypoint_tensor = keypoint_tensor.cuda()

        # ==================== Dimension handling ====================
        # Goal: Convert to (N, M, T, V, C)
        # Case 1: (T, V, C) -> (1, 1, T, V, C)
        if keypoint_tensor.dim() == 3:
            keypoint_tensor = keypoint_tensor.unsqueeze(0).unsqueeze(0)
        # Case 2: (M, T, V, C) or (N, T, V, C) -> handle ambiguity
        elif keypoint_tensor.dim() == 4:
            # Heuristic: If first dim is small (1 or 2), treat as M. Else treat as N.
            if keypoint_tensor.size(0) <= 2:
                keypoint_tensor = keypoint_tensor.unsqueeze(0)  # (1, M, T, V, C)
            else:
                keypoint_tensor = keypoint_tensor.unsqueeze(1)  # (N, 1, T, V, C)
        elif keypoint_tensor.dim() != 5:
            raise ValueError(f"Unexpected tensor shape: {keypoint_tensor.shape}")

        # Ensure M=2 (model expects 2 persons from NTU60, pad with zeros if needed)
        target_persons = 2
        current_persons = keypoint_tensor.size(1)

        if current_persons < target_persons:
            pad_shape = list(keypoint_tensor.shape)
            pad_shape[1] = target_persons - current_persons
            padding = torch.zeros(pad_shape, dtype=keypoint_tensor.dtype, device=keypoint_tensor.device)
            keypoint_tensor = torch.cat([keypoint_tensor, padding], dim=1)

        print(f"DEBUG: Final tensor shape: {keypoint_tensor.shape}, original: {original_shape}")

        # ==================== Run inference ====================
        # We bypass self._model.extract_feat/forward because the DataPreprocessor
        # in MMAction2 1.x reshapes (N, M, T, V, C) -> (N*M, T, V, C),
        # which causes the backbone to crash if it expects 5D input.
        self._model.eval()
        with torch.no_grad():
            try:
                # Step 1: Direct Backbone Call
                # This bypasses the preprocessor that flattens dimensions
                feats = self._model.backbone(keypoint_tensor)
                # Step 2: Handle backbone output (usually list/tuple of features)
                if isinstance(feats, (list, tuple)):
                    feats = feats[-1]  # Take the last feature map
                # Step 3: Direct Head Call
                # Fix attribute name: 'head' -> 'cls_head'
                if hasattr(self._model, 'cls_head'):
                    scores = self._model.cls_head(feats)
                elif hasattr(self._model, 'head'):
                    scores = self._model.head(feats)
                else:
                    raise AttributeError("Model has neither 'cls_head' nor 'head' attribute")
            except Exception as e:
                print(f"DEBUG: Direct backbone/head inference failed: {e}")
                raise e

        # ==================== Process Output ====================
        if isinstance(scores, torch.Tensor):
            scores = scores.cpu().numpy()
        # Handle batch dimension (output shape is usually (N, Num_Classes))
        if isinstance(scores, np.ndarray) and scores.ndim > 1:
            scores = scores[0]

        pred_idx = int(scores.argmax()) if scores.size > 0 else 0
        pred_label = self.label_map.get(pred_idx, f"class_{pred_idx}")

        if return_scores:
            return pred_label, scores

        return pred_label

        if return_scores:
            return pred_label, scores

        return pred_label

        if return_scores:
            return pred_label, scores

        return pred_label

    def predict_batch(self,
                     keypoints_batch: np.ndarray) -> List[str]:
        """
        Predict actions for a batch of skeleton sequences.

        Args:
            keypoints_batch: Batch array of shape (B, T, V, C) or (B, M, T, V, C)

        Returns:
            List of predicted labels
        """
        results = []

        for i in range(keypoints_batch.shape[0]):
            label = self.predict(keypoints_batch[i])
            results.append(label)

        return results

    def set_label_map(self, label_map: Dict[int, str]):
        """
        Set a custom label map.

        Args:
            label_map: Dictionary mapping class indices to label names
        """
        self.label_map = label_map

    def release(self):
        """Release model resources."""
        self._model = None
        self._cfg = None


class SlidingWindowRecognizer(ActionRecognizer):
    """
    Action recognizer with sliding window inference.

    Processes long sequences by sliding a fixed-size window and
    aggregating predictions.
    """

    def __init__(self,
                 window_size: int = 30,
                 stride: int = 10,
                 aggregation: str = "majority",
                 **kwargs):
        """
        Initialize sliding window recognizer.

        Args:
            window_size: Number of frames in each window
            stride: Step size for sliding window
            aggregation: How to aggregate predictions ("majority", "mean", "latest")
            **kwargs: Arguments passed to ActionRecognizer
        """
        super().__init__(**kwargs)
        self.window_size = window_size
        self.stride = stride
        self.aggregation = aggregation

    def predict_sequence(self,
                        keypoints: np.ndarray,
                        return_per_window: bool = False) -> Union[List[str], Tuple[List[str], List[Dict]]]:
        """
        Predict actions for a long sequence using sliding window.

        Args:
            keypoints: Keypoints array of shape (T, V, C)
            return_per_window: Whether to return per-window predictions

        Returns:
            List of predictions (one per stride position),
            or (predictions, window_details) tuple if return_per_window=True
        """
        T, V, C = keypoints.shape

        if T < self.window_size:
            # Sequence is shorter than window, pad it
            padded = np.zeros((self.window_size, V, C), dtype=keypoints.dtype)
            start = (self.window_size - T) // 2
            padded[start:start + T] = keypoints
            keypoints = padded
            T = self.window_size

        # Collect predictions for each window
        window_predictions = []
        window_scores = []
        window_positions = []

        for start_idx in range(0, T - self.window_size + 1, self.stride):
            end_idx = start_idx + self.window_size
            window = keypoints[start_idx:end_idx]

            label, scores = self.predict(window, return_scores=True)

            window_predictions.append(label)
            window_scores.append(scores)
            window_positions.append((start_idx, end_idx))

        if not window_predictions:
            # Empty result, return single prediction on entire sequence
            label = self.predict(keypoints[:self.window_size])
            window_predictions = [label]
            window_positions = [(0, min(self.window_size, T))]

        if return_per_window:
            details = [
                {
                    "label": label,
                    "scores": scores,
                    "position": pos,
                }
                for label, scores, pos in zip(window_predictions, window_scores, window_positions)
            ]
            return window_predictions, details

        return window_predictions

    def aggregate_predictions(self,
                             predictions: List[str],
                             window_positions: List[Tuple[int, int]]) -> List[Tuple[int, int, str]]:
        """
        Aggregate sliding window predictions into frame-level predictions.

        Args:
            predictions: List of predicted labels for each window
            window_positions: List of (start, end) frame indices for each window

        Returns:
            List of (start_frame, end_frame, label) tuples
        """
        if self.aggregation == "majority":
            # Use majority voting for overlapping windows
            frame_votes = {}

            for pred, (start, end) in zip(predictions, window_positions):
                for frame in range(start, end):
                    if frame not in frame_votes:
                        frame_votes[frame] = {}
                    frame_votes[frame][pred] = frame_votes[frame].get(pred, 0) + 1

            # Get majority vote for each frame
            frame_predictions = []
            current_label = None
            start_frame = 0

            for frame in sorted(frame_votes.keys()):
                votes = frame_votes[frame]
                label = max(votes, key=votes.get)

                if current_label is None:
                    current_label = label
                    start_frame = frame
                elif label != current_label:
                    frame_predictions.append((start_frame, frame, current_label))
                    current_label = label
                    start_frame = frame

            if current_label is not None:
                frame_predictions.append((start_frame, frame + 1, current_label))

            return frame_predictions

        elif self.aggregation == "latest":
            # Use the prediction from the latest window covering each frame
            result = []
            for pred, (start, end) in zip(predictions, window_positions):
                result.append((start, end, pred))
            return result

        elif self.aggregation == "mean":
            # Compute mean scores across windows
            # (requires scores, not just labels)
            raise NotImplementedError("Mean aggregation requires scores")

        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")


class StreamingRecognizer(ActionRecognizer):
    """
    Streaming action recognizer for real-time inference.

    Maintains a buffer of recent frames and continuously predicts.
    """

    def __init__(self,
                 window_size: int = 30,
                 **kwargs):
        """
        Initialize streaming recognizer.

        Args:
            window_size: Number of frames to buffer for prediction
            **kwargs: Arguments passed to ActionRecognizer
        """
        super().__init__(**kwargs)
        self.window_size = window_size
        self._buffer = deque(maxlen=window_size)
        self._prediction_history = deque(maxlen=100)

    def add_frame(self, keypoints: np.ndarray) -> Optional[str]:
        """
        Add a new frame and predict if buffer is full.

        Args:
            keypoints: Single frame keypoints of shape (V, C)

        Returns:
            Prediction if buffer is full, None otherwise
        """
        self._buffer.append(keypoints)

        if len(self._buffer) >= self.window_size:
            # Convert buffer to array
            window = np.stack(list(self._buffer), axis=0)
            prediction = self.predict(window)
            self._prediction_history.append(prediction)
            return prediction

        return None

    def get_current_prediction(self) -> Optional[str]:
        """
        Get prediction for current buffer contents.

        Returns:
            Prediction if buffer has enough frames, None otherwise
        """
        if len(self._buffer) < self.window_size:
            return None

        window = np.stack(list(self._buffer), axis=0)
        prediction = super().predict(window)
        return prediction

    def reset(self):
        """Clear the buffer."""
        self._buffer.clear()
        self._prediction_history.clear()

    def get_buffer(self) -> np.ndarray:
        """
        Get current buffer contents.

        Returns:
            Buffer as array, padded with zeros if not full
        """
        if len(self._buffer) == 0:
            return np.zeros((self.window_size, 17, 3))

        result = np.stack(list(self._buffer), axis=0)

        if len(result) < self.window_size:
            padding = np.zeros((self.window_size - len(result), 17, 3))
            result = np.concatenate([padding, result], axis=0)

        return result


class MultiStreamRecognizer:
    """
    Multi-stream action recognizer that combines joint, bone, and motion streams.

    This mimics the 2S-AGCN architecture which processes joint and bone
    modalities separately and combines the results.

    Usage:
        # Create with separate pretrained models
        joint_model = ActionRecognizer(config_path='...', checkpoint_path='joint.pth')
        bone_model = ActionRecognizer(config_path='...', checkpoint_path='bone.pth')

        recognizer = MultiStreamRecognizer(
            joint_recognizer=joint_model,
            bone_recognizer=bone_model,
            fusion="weighted"
        )

        # Predict
        label, scores = recognizer.predict(keypoints, return_scores=True)
    """

    def __init__(self,
                 joint_recognizer: ActionRecognizer,
                 bone_recognizer: ActionRecognizer,
                 motion_recognizer: Optional[ActionRecognizer] = None,
                 fusion: str = "weighted"):
        """
        Initialize multi-stream recognizer.

        Args:
            joint_recognizer: Recognizer for joint modality (original coordinates)
            bone_recognizer: Recognizer for bone modality (directional vectors)
            motion_recognizer: Optional recognizer for motion modality (temporal differences)
            fusion: Fusion method ("average", "max", "weighted", "softmax")
        """
        self.joint_recognizer = joint_recognizer
        self.bone_recognizer = bone_recognizer
        self.motion_recognizer = motion_recognizer
        self.fusion = fusion

        # Fusion weights (can be learned or fixed)
        # 2S-AGCN typically uses 0.5:0.5 for joint:bone
        self.weights = {
            "joint": 0.5,
            "bone": 0.5,
            "motion": 0.0,
        }

        if motion_recognizer is not None:
            self.weights["joint"] = 0.4
            self.weights["bone"] = 0.4
            self.weights["motion"] = 0.2

    @classmethod
    def from_pretrained(cls,
                       joint_checkpoint: str,
                       bone_checkpoint: str,
                       config_path: Optional[str] = None,
                       device: str = "cpu",
                       **kwargs) -> 'MultiStreamRecognizer':
        """
        Create a MultiStreamRecognizer from pretrained checkpoints.

        Args:
            joint_checkpoint: Path to joint stream checkpoint
            bone_checkpoint: Path to bone stream checkpoint
            config_path: Path to model config (same for both streams)
            device: Device to run on
            **kwargs: Additional arguments for MultiStreamRecognizer

        Returns:
            Configured MultiStreamRecognizer instance

        Example:
            recognizer = MultiStreamRecognizer.from_pretrained(
                joint_checkpoint='checkpoints/2s-agcn_joint_ntu60.pth',
                bone_checkpoint='checkpoints/2s-agcn_bone_ntu60.pth',
                device='cuda'
            )
        """
        from .skeleton_preprocessor import SkeletonPreprocessor

        # Initialize recognizers with pretrained weights
        joint_recognizer = ActionRecognizer(
            config_path=config_path,
            checkpoint_path=joint_checkpoint,
            device=device
        )

        bone_recognizer = ActionRecognizer(
            config_path=config_path,
            checkpoint_path=bone_checkpoint,
            device=device
        )

        return cls(
            joint_recognizer=joint_recognizer,
            bone_recognizer=bone_recognizer,
            **kwargs
        )

    def predict(self,
                keypoints: np.ndarray,
                return_scores: bool = False) -> Union[str, Tuple[str, np.ndarray]]:
        """
        Predict action by fusing multiple modalities.

        This method computes bone data from keypoints if not provided,
        then runs both streams and fuses the predictions.

        Args:
            keypoints: Raw keypoints array (T, V, C)
            return_scores: Whether to return fused score array

        Returns:
            Predicted label, or (label, fused_scores) tuple
        """
        from .skeleton_preprocessor import SkeletonPreprocessor

        preprocessor = SkeletonPreprocessor()

        # Compute bone data from keypoints
        joint_data = preprocessor.transform_to_model_format(
            keypoints,
            modality="joint"
        )
        bone_data = preprocessor.transform_to_model_format(
            keypoints,
            modality="bone"
        )

        # Get predictions from each stream
        _, joint_scores = self.joint_recognizer.predict(joint_data, return_scores=True)
        _, bone_scores = self.bone_recognizer.predict(bone_data, return_scores=True)

        # Normalize scores (apply softmax)
        joint_probs = self._softmax(joint_scores)
        bone_probs = self._softmax(bone_scores)

        # Fuse scores
        if self.fusion == "average":
            fused_probs = (joint_probs + bone_probs) / 2

            if self.motion_recognizer is not None:
                motion_data = preprocessor.transform_to_model_format(
                    keypoints,
                    modality="motion"
                )
                _, motion_scores = self.motion_recognizer.predict(motion_data, return_scores=True)
                motion_probs = self._softmax(motion_scores)
                fused_probs = (joint_probs + bone_probs + motion_probs) / 3

        elif self.fusion == "max":
            fused_probs = np.maximum(joint_probs, bone_probs)

            if self.motion_recognizer is not None:
                motion_data = preprocessor.transform_to_model_format(
                    keypoints,
                    modality="motion"
                )
                _, motion_scores = self.motion_recognizer.predict(motion_data, return_scores=True)
                motion_probs = self._softmax(motion_scores)
                fused_probs = np.maximum(fused_probs, motion_probs)

        elif self.fusion == "weighted":
            fused_probs = (
                self.weights["joint"] * joint_probs +
                self.weights["bone"] * bone_probs
            )

            if self.motion_recognizer is not None:
                motion_data = preprocessor.transform_to_model_format(
                    keypoints,
                    modality="motion"
                )
                _, motion_scores = self.motion_recognizer.predict(motion_data, return_scores=True)
                motion_probs = self._softmax(motion_scores)
                fused_probs += self.weights["motion"] * motion_probs

        elif self.fusion == "softmax":
            # Apply temperature scaling and sum before softmax
            temperature = 2.0
            fused_logits = (joint_scores / temperature) + (bone_scores / temperature)
            fused_probs = self._softmax(fused_logits)

            if self.motion_recognizer is not None:
                motion_data = preprocessor.transform_to_model_format(
                    keypoints,
                    modality="motion"
                )
                _, motion_scores = self.motion_recognizer.predict(motion_data, return_scores=True)
                fused_logits += motion_scores / temperature
                fused_probs = self._softmax(fused_logits)

        else:
            raise ValueError(f"Unknown fusion method: {self.fusion}")

        # Get final prediction
        pred_idx = fused_probs.argmax()
        pred_label = self.joint_recognizer.label_map.get(pred_idx, f"class_{pred_idx}")

        if return_scores:
            return pred_label, fused_probs

        return pred_label

    def predict_from_modalities(self,
                               joint_data: np.ndarray,
                               bone_data: np.ndarray,
                               motion_data: Optional[np.ndarray] = None,
                               return_scores: bool = False) -> Union[str, Tuple[str, np.ndarray]]:
        """
        Predict action from pre-computed modalities.

        Use this if you have already computed the bone/motion data.

        Args:
            joint_data: Joint coordinates (T, V, C)
            bone_data: Bone vectors (T, V, C)
            motion_data: Optional motion vectors (T, V, C)
            return_scores: Whether to return full score array

        Returns:
            Predicted label, or (label, fused_scores) tuple
        """
        # Get predictions from each stream
        _, joint_scores = self.joint_recognizer.predict(joint_data, return_scores=True)
        _, bone_scores = self.bone_recognizer.predict(bone_data, return_scores=True)

        # Normalize scores
        joint_scores = self._softmax(joint_scores)
        bone_scores = self._softmax(bone_scores)

        # Fuse scores
        if self.fusion == "average":
            fused_scores = (joint_scores + bone_scores) / 2

            if self.motion_recognizer is not None and motion_data is not None:
                _, motion_scores = self.motion_recognizer.predict(motion_data, return_scores=True)
                motion_scores = self._softmax(motion_scores)
                fused_scores = (joint_scores + bone_scores + motion_scores) / 3

        elif self.fusion == "max":
            fused_scores = np.maximum(joint_scores, bone_scores)

            if self.motion_recognizer is not None and motion_data is not None:
                _, motion_scores = self.motion_recognizer.predict(motion_data, return_scores=True)
                motion_scores = self._softmax(motion_scores)
                fused_scores = np.maximum(fused_scores, motion_scores)

        elif self.fusion == "weighted":
            fused_scores = (
                self.weights["joint"] * joint_scores +
                self.weights["bone"] * bone_scores
            )

            if self.motion_recognizer is not None and motion_data is not None:
                _, motion_scores = self.motion_recognizer.predict(motion_data, return_scores=True)
                motion_scores = self._softmax(motion_scores)
                fused_scores += self.weights["motion"] * motion_scores

        else:
            raise ValueError(f"Unknown fusion method: {self.fusion}")

        # Get final prediction
        pred_idx = fused_scores.argmax()
        pred_label = self.joint_recognizer.label_map.get(pred_idx, f"class_{pred_idx}")

        if return_scores:
            return pred_label, fused_scores

        return pred_label

    def _softmax(self, scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Apply softmax normalization."""
        exp_scores = np.exp(scores / temperature)
        return exp_scores / exp_scores.sum()

    def set_weights(self, joint: float, bone: float, motion: float = 0.0):
        """
        Set fusion weights.

        Args:
            joint: Weight for joint stream
            bone: Weight for bone stream
            motion: Weight for motion stream
        """
        total = joint + bone + motion
        self.weights = {
            "joint": joint / total,
            "bone": bone / total,
            "motion": motion / total,
        }


class EnsembleRecognizer:
    """
    Ensemble recognizer that combines predictions from multiple models.
    """

    def __init__(self,
                 models: List[ActionRecognizer],
                 voting: str = "soft"):
        """
        Initialize ensemble recognizer.

        Args:
            models: List of action recognizers
            voting: Voting strategy ("hard", "soft")
        """
        self.models = models
        self.voting = voting

    def predict(self,
                keypoints: np.ndarray,
                return_scores: bool = False) -> Union[str, Tuple[str, np.ndarray]]:
        """
        Predict action by ensembling multiple models.

        Args:
            keypoints: Keypoints array
            return_scores: Whether to return full score array

        Returns:
            Predicted label, or (label, scores) tuple
        """
        all_scores = []

        for model in self.models:
            _, scores = model.predict(keypoints, return_scores=True)
            all_scores.append(scores)

        all_scores = np.array(all_scores)

        if self.voting == "hard":
            # Majority voting
            predictions = [s.argmax() for s in all_scores]
            from collections import Counter
            pred_idx = Counter(predictions).most_common(1)[0][0]
            fused_scores = all_scores.mean(axis=0)

        elif self.voting == "soft":
            # Soft voting (average probabilities)
            probs = np.array([self._softmax(s) for s in all_scores])
            fused_scores = probs.mean(axis=0)
            pred_idx = fused_scores.argmax()

        else:
            raise ValueError(f"Unknown voting method: {self.voting}")

        pred_label = self.models[0].label_map.get(pred_idx, f"class_{pred_idx}")

        if return_scores:
            return pred_label, fused_scores

        return pred_label

    def _softmax(self, scores: np.ndarray) -> np.ndarray:
        """Apply softmax normalization."""
        exp_scores = np.exp(scores - scores.max())  # For numerical stability
        return exp_scores / exp_scores.sum()


class DummyActionRecognizer:
    """
    Dummy action recognizer for testing without models.

    Returns predictions based on simple heuristics.
    """

    def __init__(self, label_map: Optional[Dict[int, str]] = None):
        """Initialize dummy recognizer."""
        self.label_map = label_map or {
            0: "standing",
            1: "squat",
            2: "plank_down",
            3: "plank_up",
            4: "jump_forward",
            5: "stand_up",
            6: "complete",
        }
        self.config_path = None
        self.checkpoint_path = None
        self.device = "cpu"

    def predict(self,
                keypoints: np.ndarray,
                return_scores: bool = False) -> Union[str, Tuple[str, np.ndarray]]:
        """
        Generate dummy predictions based on keypoint positions.

        Args:
            keypoints: Keypoints array of shape (T, V, C)
            return_scores: Whether to return scores

        Returns:
            Predicted label, or (label, scores) tuple
        """
        # Compute average body position across frames
        if keypoints.ndim == 3:
            avg_keypoints = keypoints.mean(axis=0)
        else:
            avg_keypoints = keypoints

        # Simple heuristics based on body position
        # COCO format: 11=left_hip, 12=right_hip, 13=left_knee, 14=right_knee
        # 15=left_ankle, 16=right_ankle, 0=nose
        
        num_classes = len(self.label_map)
        scores = np.random.rand(num_classes)
        scores = scores / scores.sum()

        # Heuristic classification based on keypoint positions
        try:
            if avg_keypoints.shape[0] >= 17:
                hip_y = avg_keypoints[11:13, 1].mean()  # Hip y-coordinate
                knee_y = avg_keypoints[13:15, 1].mean()  # Knee y-coordinate
                ankle_y = avg_keypoints[15:17, 1].mean()  # Ankle y-coordinate
                nose_y = avg_keypoints[0, 1]
                
                body_height = ankle_y - nose_y
                
                if knee_y - hip_y > body_height * 0.3:
                    # Knees significantly below hips - squat
                    pred_idx = 1
                elif hip_y > nose_y + body_height * 0.5:
                    # Hips high - plank
                    pred_idx = 2
                else:
                    # Default to standing
                    pred_idx = 0
            else:
                pred_idx = 0
        except Exception:
            pred_idx = 0

        scores[pred_idx] += 0.5  # Boost confidence
        scores = scores / scores.sum()  # Renormalize

        pred_label = self.label_map[pred_idx]

        if return_scores:
            return pred_label, scores

        return pred_label
