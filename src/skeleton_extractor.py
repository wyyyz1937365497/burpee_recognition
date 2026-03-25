"""
Skeleton Extraction Module (Fixed Version)

This module handles extraction of skeleton keypoints from video frames using:
1. YOLOv8-Pose (recommended) - Fast, integrated pose estimation
2. MMDetection + MMPose - Traditional two-stage approach

Output format: COCO 17 keypoints with (x, y, confidence) for each joint.

Fixed issues:
- Updated MMPose API imports for 1.x version
- Fixed inference_top_down_pose_model API changes
- Added YOLOv8-Pose support for faster inference
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import warnings


class SkeletonExtractor:
    """
    Extract skeleton keypoints from video frames.

    Pipeline:
    1. Use MMDetection to detect persons in each frame
    2. Use MMPose to estimate pose for each detected person
    3. Format output as COCO 17 keypoints
    """

    def __init__(self,
                 detection_config: Optional[str] = None,
                 detection_checkpoint: Optional[str] = None,
                 pose_config: Optional[str] = None,
                 pose_checkpoint: Optional[str] = None,
                 device: str = "cpu",
                 backend: str = "auto"):
        """
        Initialize the skeleton extractor.

        Args:
            detection_config: Path to MMDetection config file
            detection_checkpoint: Path to MMDetection checkpoint
            pose_config: Path to MMPose config file
            pose_checkpoint: Path to MMPose checkpoint
            device: Device to run inference on ("cpu" or "cuda")
            backend: Which backend to use ("yolo", "mmdet", "auto")
                - "yolo": Use YOLOv8-Pose (recommended, faster)
                - "mmdet": Use MMDetection + MMPose
                - "auto": Automatically choose based on availability
        """
        self.detection_config = detection_config
        self.detection_checkpoint = detection_checkpoint
        self.pose_config = pose_config
        self.pose_checkpoint = pose_checkpoint
        self.device = device
        self.backend = backend

        # Model instances (lazy loaded)
        self._detector = None
        self._pose_estimator = None
        self._yolo_model = None

        # Default configurations
        self._default_detection_config = "configs/detection/faster-rcnn_r50_fpn_1x_coco.py"
        self._default_pose_config = "configs/pose/rtmpose-m_8xb256-420e_coco-256x192.py"

        # Determine which backend to use
        self._use_yolo = self._should_use_yolo()

    def _should_use_yolo(self) -> bool:
        """Determine if YOLOv8-Pose should be used based on backend setting and availability."""
        if self.backend == "yolo":
            return True
        elif self.backend == "mmdet":
            return False
        else:  # auto
            try:
                import ultralytics
                return True
            except ImportError:
                return False

    def initialize_yolo_model(self):
        """Initialize YOLOv8-Pose model."""
        if self._yolo_model is not None:
            return

        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "Ultralytics not installed. Install with: "
                "pip install ultralytics"
            )

        # Use YOLOv8-Pose model (nano for speed, can use 's', 'm', 'l', 'x' for accuracy)
        model_name = "yolov8n-pose.pt"
        self._yolo_model = YOLO(model_name)

        # Set device
        if self.device == "cuda" or self.device.startswith("cuda:"):
            self._yolo_model.to(self.device)

    def initialize_detector(self):
        """Initialize the person detector (MMDetection)."""
        if self._detector is not None:
            return

        try:
            # MMDetection 3.x API
            from mmdet.apis import init_detector
        except ImportError:
            raise ImportError(
                "MMDetection not installed. Install with: "
                "pip install mmdet>=3.0.0"
            )

        config_path = self.detection_config or self._default_detection_config
        checkpoint_path = self.detection_checkpoint

        self._detector = init_detector(
            config_path,
            checkpoint_path,
            device=self.device
        )

    def initialize_pose_estimator(self):
        """Initialize the pose estimator (MMPose)."""
        if self._pose_estimator is not None:
            return

        try:
            # MMPose 1.x API
            from mmpose.apis import init_pose_estimator
            from mmpose.utils import register_all_modules
            register_all_modules()
        except ImportError:
            try:
                # Fallback for older versions
                from mmpose.apis import init_pose_model
                self._init_pose_old_style()
                return
            except ImportError:
                raise ImportError(
                    "MMPose not installed. Install with: "
                    "pip install mmpose>=1.0.0"
                )

        config_path = self.pose_config or self._default_pose_config
        checkpoint_path = self.pose_checkpoint

        self._pose_estimator = init_pose_estimator(
            config_path,
            checkpoint_path,
            device=self.device
        )

    def _init_pose_old_style(self):
        """Initialize pose estimator using old MMPose API."""
        from mmpose.apis import init_pose_model
        
        config_path = self.pose_config or self._default_pose_config
        checkpoint_path = self.pose_checkpoint
        
        self._pose_estimator = init_pose_model(
            config_path,
            checkpoint_path,
            device=self.device
        )
        self._use_old_api = True

    def _extract_with_yolo(self,
                          image: np.ndarray,
                          person_id: int = 0) -> Optional[np.ndarray]:
        """
        Extract skeleton keypoints using YOLOv8-Pose.

        Args:
            image: Input image as numpy array (H, W, C) in BGR format
            person_id: Which person to extract if multiple detected (0=first)

        Returns:
            Keypoints array of shape (17, 3) with [x, y, score],
            or None if no person detected
        """
        if self._yolo_model is None:
            self.initialize_yolo_model()

        # Run YOLOv8-Pose inference
        results = self._yolo_model(image, verbose=False)

        if not results or len(results) == 0:
            return None

        # Get first result
        result = results[0]

        # Check if any person detected
        if result.keypoints is None or len(result.keypoints) == 0:
            return None

        # Get keypoints for the specified person
        # YOLO format: (num_persons, 17, 3) where 3 is (x, y, confidence)
        keypoints_data = result.keypoints.data

        if len(keypoints_data) == 0:
            return None

        # Select person by ID
        if person_id >= len(keypoints_data):
            if len(keypoints_data) > 0:
                person_id = len(keypoints_data) - 1
            else:
                return None

        # Convert to numpy and return
        keypoints = keypoints_data[person_id].cpu().numpy()

        return keypoints

    def extract_from_image(self,
                          image: np.ndarray,
                          person_id: int = 0) -> Optional[np.ndarray]:
        """
        Extract skeleton keypoints from a single image.

        Args:
            image: Input image as numpy array (H, W, C) in BGR format
            person_id: Which person to extract if multiple detected (0=first)

        Returns:
            Keypoints array of shape (17, 3) with [x, y, score],
            or None if no person detected
        """
        # Use YOLO if available and configured
        if self._use_yolo:
            return self._extract_with_yolo(image, person_id)

        # Fall back to MMDetection + MMPose
        # Initialize models if needed
        if self._detector is None:
            self.initialize_detector()
        if self._pose_estimator is None:
            self.initialize_pose_estimator()

        try:
            from mmdet.apis import inference_detector
        except ImportError:
            raise ImportError("MMDetection not installed")

        # Detect persons
        det_result = inference_detector(self._detector, image)

        # Get person detections (class 0 in COCO)
        if isinstance(det_result, tuple):
            person_detections = det_result[0]  # (N, 5) array
        else:
            person_detections = det_result.pred_instances

        # Handle different result formats
        if hasattr(person_detections, 'bboxes'):
            # MMDetection 3.x format
            bboxes = person_detections.bboxes.cpu().numpy()
            scores = person_detections.scores.cpu().numpy()
            person_detections = np.concatenate([bboxes, scores[:, None]], axis=1)
        else:
            person_detections = np.array(person_detections)

        # Filter by confidence
        conf_threshold = 0.5
        valid_mask = person_detections[:, 4] > conf_threshold
        valid_detections = person_detections[valid_mask]

        if len(valid_detections) == 0:
            return None

        # Select the specified person
        if person_id >= len(valid_detections):
            warnings.warn(f"Person {person_id} not found, using last valid person")
            person_id = len(valid_detections) - 1

        bbox = valid_detections[person_id, :4]

        # Estimate pose
        keypoints = self._estimate_pose(image, bbox)

        return keypoints

    def _estimate_pose(self, image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """
        Estimate pose for a single bounding box.

        Args:
            image: Input image
            bbox: Bounding box [x1, y1, x2, y2]

        Returns:
            Keypoints array (17, 3)
        """
        try:
            # MMPose 1.x API
            from mmpose.apis import inference_top_down_pose_model
            
            pose_results = inference_top_down_pose_model(
                self._pose_estimator,
                image,
                bboxes=[bbox]
            )
            
            if pose_results and len(pose_results) > 0:
                if hasattr(pose_results[0], 'pred_instances'):
                    # New format
                    keypoints = pose_results[0].pred_instances.keypoints
                    if hasattr(keypoints, 'cpu'):
                        keypoints = keypoints.cpu().numpy()
                    scores = pose_results[0].pred_instances.keypoint_scores
                    if hasattr(scores, 'cpu'):
                        scores = scores.cpu().numpy()
                    # Combine keypoints and scores
                    result = np.zeros((keypoints.shape[1], 3))
                    result[:, :2] = keypoints[0]
                    result[:, 2] = scores[0]
                    return result
                else:
                    # Old format
                    return pose_results[0]['keypoints']
            else:
                return np.zeros((17, 3))
                
        except ImportError:
            # Fallback to old API
            return self._estimate_pose_old_style(image, bbox)
    
    def _estimate_pose_old_style(self, image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """Estimate pose using old MMPose API."""
        try:
            from mmpose.apis import inference_top_down_pose_model as inference_pose_old
        except ImportError:
            from mmpose.apis import inference_topdown_pose_model as inference_pose_old
        
        pose_result, _ = inference_pose_old(
            self._pose_estimator,
            image,
            bbox[np.newaxis, :]
        )
        
        if pose_result and len(pose_result) > 0:
            return pose_result[0]['keypoints']
        return np.zeros((17, 3))

    def extract_from_video(self,
                          video_path: str,
                          max_frames: Optional[int] = None,
                          fps: Optional[int] = None,
                          person_id: int = 0) -> np.ndarray:
        """
        Extract skeleton keypoints from a video file.

        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to process
            fps: Target FPS for frame sampling (None=original FPS)
            person_id: Which person to track

        Returns:
            Keypoints array of shape (T, 17, 3) where T=num_frames
        """
        import cv2

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Get video properties
        original_fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Calculate frame indices to sample
        if fps is not None:
            frame_skip = max(1, original_fps // fps)
        else:
            frame_skip = 1

        frame_indices = list(range(0, total_frames, frame_skip))

        if max_frames is not None:
            frame_indices = frame_indices[:max_frames]

        # Process frames
        keypoints_list = []

        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if not ret:
                break

            keypoints = self.extract_from_image(frame, person_id=person_id)
            if keypoints is not None:
                keypoints_list.append(keypoints)
            else:
                # Pad with zeros for missing frames
                keypoints_list.append(np.zeros((17, 3)))

        cap.release()

        if not keypoints_list:
            return np.zeros((1, 17, 3))

        return np.stack(keypoints_list, axis=0)

    def extract_from_frames(self,
                           frames: List[np.ndarray],
                           person_id: int = 0) -> np.ndarray:
        """
        Extract skeleton keypoints from a list of frames.

        Args:
            frames: List of image arrays
            person_id: Which person to track

        Returns:
            Keypoints array of shape (T, 17, 3)
        """
        keypoints_list = []

        for frame in frames:
            keypoints = self.extract_from_image(frame, person_id=person_id)
            if keypoints is not None:
                keypoints_list.append(keypoints)
            else:
                keypoints_list.append(np.zeros((17, 3)))

        if not keypoints_list:
            return np.zeros((1, 17, 3))

        return np.stack(keypoints_list, axis=0)

    def extract_multiple_persons(self,
                                image: np.ndarray,
                                max_persons: int = 5) -> List[Dict]:
        """
        Extract skeleton keypoints for all detected persons.

        Args:
            image: Input image
            max_persons: Maximum number of persons to process

        Returns:
            List of dicts containing keypoints and bbox for each person
        """
        if self._detector is None:
            self.initialize_detector()
        if self._pose_estimator is None:
            self.initialize_pose_estimator()

        try:
            from mmdet.apis import inference_detector
        except ImportError:
            raise ImportError("MMDetection not installed")

        # Detect persons
        det_result = inference_detector(self._detector, image)

        if isinstance(det_result, tuple):
            person_detections = det_result[0]
        else:
            person_detections = det_result.pred_instances

        # Handle different result formats
        if hasattr(person_detections, 'bboxes'):
            bboxes = person_detections.bboxes.cpu().numpy()
            scores = person_detections.scores.cpu().numpy()
            person_detections = np.concatenate([bboxes, scores[:, None]], axis=1)
        else:
            person_detections = np.array(person_detections)

        # Filter by confidence
        conf_threshold = 0.5
        valid_mask = person_detections[:, 4] > conf_threshold
        valid_detections = person_detections[valid_mask]

        if len(valid_detections) == 0:
            return []

        # Limit to max_persons
        valid_detections = valid_detections[:max_persons]

        # Estimate poses for all persons
        bboxes = valid_detections[:, :4]
        
        try:
            from mmpose.apis import inference_top_down_pose_model
            pose_results = inference_top_down_pose_model(
                self._pose_estimator,
                image,
                bboxes=bboxes
            )
        except ImportError:
            # Fallback
            pose_results = []
            for bbox in bboxes:
                kp = self._estimate_pose(image, bbox)
                pose_results.append({'keypoints': kp})

        # Format results
        results = []
        for i, pose_result in enumerate(pose_results):
            if hasattr(pose_result, 'pred_instances'):
                keypoints = pose_result.pred_instances.keypoints
                if hasattr(keypoints, 'cpu'):
                    keypoints = keypoints.cpu().numpy()
                keypoints = keypoints[0] if keypoints.ndim == 3 else keypoints
            else:
                keypoints = pose_result['keypoints']
            
            results.append({
                "person_id": i,
                "keypoints": keypoints,
                "bbox": bboxes[i],
                "score": valid_detections[i, 4]
            })

        return results

    def set_device(self, device: str):
        """
        Change the inference device.

        Args:
            device: "cpu" or "cuda"
        """
        self.device = device
        # Models will be re-initialized on next inference

    def release(self):
        """Release model resources."""
        self._detector = None
        self._pose_estimator = None


class CachedSkeletonExtractor(SkeletonExtractor):
    """
    Skeleton extractor with caching for faster repeated processing.
    """

    def __init__(self, cache_dir: Optional[str] = None, **kwargs):
        """
        Initialize cached extractor.

        Args:
            cache_dir: Directory for cache files
            **kwargs: Arguments passed to SkeletonExtractor
        """
        super().__init__(**kwargs)
        self.cache_dir = cache_dir
        self._cache = {}

    def extract_from_video(self,
                          video_path: str,
                          force_recompute: bool = False,
                          **kwargs) -> np.ndarray:
        """
        Extract keypoints with caching.

        Args:
            video_path: Path to video file
            force_recompute: Force recomputation even if cached
            **kwargs: Arguments passed to parent method

        Returns:
            Keypoints array
        """
        import os
        import hashlib

        # Create cache key from video path and options
        key_data = f"{video_path}_{kwargs}"
        cache_key = hashlib.md5(key_data.encode()).hexdigest()

        if not force_recompute and cache_key in self._cache:
            return self._cache[cache_key]

        # Check disk cache
        if self.cache_dir and not force_recompute:
            cache_path = os.path.join(self.cache_dir, f"{cache_key}.npy")
            if os.path.exists(cache_path):
                keypoints = np.load(cache_path)
                self._cache[cache_key] = keypoints
                return keypoints

        # Compute keypoints
        keypoints = super().extract_from_video(video_path, **kwargs)

        # Save to cache
        self._cache[cache_key] = keypoints

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            cache_path = os.path.join(self.cache_dir, f"{cache_key}.npy")
            np.save(cache_path, keypoints)

        return keypoints

    def clear_cache(self):
        """Clear the in-memory cache."""
        self._cache.clear()

    def save_cache(self):
        """Save in-memory cache to disk."""
        if self.cache_dir:
            import os
            import hashlib

            for key, value in self._cache.items():
                cache_path = os.path.join(self.cache_dir, f"{key}.npy")
                np.save(cache_path, value)


class DummySkeletonExtractor:
    """
    Dummy skeleton extractor for testing without models.

    Returns synthetic keypoints for testing purposes.
    """

    def __init__(self, num_joints: int = 17):
        """
        Initialize dummy extractor.

        Args:
            num_joints: Number of keypoints to generate
        """
        self.num_joints = num_joints

    def extract_from_image(self,
                          image: np.ndarray,
                          person_id: int = 0) -> np.ndarray:
        """Generate dummy keypoints for an image."""
        h, w = image.shape[:2]

        # Generate a simple standing pose
        keypoints = self._generate_standing_pose(h, w)

        return keypoints

    def extract_from_video(self,
                          video_path: str,
                          max_frames: Optional[int] = None,
                          **kwargs) -> np.ndarray:
        """Generate dummy keypoints for a video."""
        import cv2

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            return np.zeros((1, self.num_joints, 3))

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if max_frames:
            total_frames = min(total_frames, max_frames)

        cap.release()

        # Generate synthetic keypoints
        keypoints_list = []
        for i in range(total_frames):
            # Vary pose slightly across frames
            keypoints = self._generate_synthetic_pose(frame_idx=i,
                                                     total_frames=total_frames)
            keypoints_list.append(keypoints)

        return np.stack(keypoints_list, axis=0)

    def _generate_standing_pose(self, height: int, width: int) -> np.ndarray:
        """Generate a standing person pose."""
        # COCO format 17 keypoints
        keypoints = np.zeros((17, 3))

        # Image center
        cx, cy = width / 2, height / 2

        # Head (approximate)
        scale = min(width, height) / 4
        keypoints[0] = [cx, cy - 3*scale, 0.9]  # nose
        keypoints[1] = [cx - scale*0.2, cy - 3.1*scale, 0.9]  # left_eye
        keypoints[2] = [cx + scale*0.2, cy - 3.1*scale, 0.9]  # right_eye
        keypoints[3] = [cx - scale*0.3, cy - 3*scale, 0.9]  # left_ear
        keypoints[4] = [cx + scale*0.3, cy - 3*scale, 0.9]  # right_ear

        # Shoulders
        keypoints[5] = [cx - scale*0.4, cy - 2*scale, 0.9]  # left_shoulder
        keypoints[6] = [cx + scale*0.4, cy - 2*scale, 0.9]  # right_shoulder

        # Elbows
        keypoints[7] = [cx - scale*0.5, cy - scale, 0.9]  # left_elbow
        keypoints[8] = [cx + scale*0.5, cy - scale, 0.9]  # right_elbow

        # Wrists
        keypoints[9] = [cx - scale*0.4, cy, 0.9]  # left_wrist
        keypoints[10] = [cx + scale*0.4, cy, 0.9]  # right_wrist

        # Hips
        keypoints[11] = [cx - scale*0.3, cy, 0.9]  # left_hip
        keypoints[12] = [cx + scale*0.3, cy, 0.9]  # right_hip

        # Knees
        keypoints[13] = [cx - scale*0.3, cy + scale, 0.9]  # left_knee
        keypoints[14] = [cx + scale*0.3, cy + scale, 0.9]  # right_knee

        # Ankles
        keypoints[15] = [cx - scale*0.3, cy + 2*scale, 0.9]  # left_ankle
        keypoints[16] = [cx + scale*0.3, cy + 2*scale, 0.9]  # right_ankle

        return keypoints

    def _generate_synthetic_pose(self,
                                 frame_idx: int,
                                 total_frames: int) -> np.ndarray:
        """Generate a synthetic burpee-like pose sequence."""
        height, width = 480, 640
        keypoints = self._generate_standing_pose(height, width)

        # Simulate burpee motion
        progress = frame_idx / max(total_frames, 1)

        # Squat phase (0-20%)
        if progress < 0.2:
            t = progress / 0.2
            keypoints[11:17, 1] += t * 50  # Lower body

        # Plank phase (20-50%)
        elif progress < 0.5:
            t = (progress - 0.2) / 0.3
            # Transition to plank
            keypoints[:, 1] += (1-t) * 50
            keypoints[:, 0] += t * 100  # Move right

        # Jump phase (50-80%)
        elif progress < 0.8:
            t = (progress - 0.5) / 0.3
            # Return to standing
            keypoints[:, 0] += (1-t) * 100

        return keypoints


def extract_keypoints_batch(video_paths: List[str],
                           extractor: SkeletonExtractor,
                           **kwargs) -> List[np.ndarray]:
    """
    Extract keypoints from multiple videos.

    Args:
        video_paths: List of video file paths
        extractor: SkeletonExtractor instance
        **kwargs: Arguments passed to extract_from_video

    Returns:
        List of keypoints arrays
    """
    results = []

    for video_path in video_paths:
        keypoints = extractor.extract_from_video(video_path, **kwargs)
        results.append(keypoints)

    return results
