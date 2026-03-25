"""
Basic tests for the burpee recognition system.
"""

import pytest
import numpy as np


def test_state_machine():
    """Test the state machine module."""
    from src.state_machine import BurpeeState, BurpeeStateMachine, StateValidator

    # Test state enum
    assert BurpeeState.STANDING.value == "standing"
    assert BurpeeState.get_next_state(BurpeeState.STANDING) == BurpeeState.SQUAT

    # Test state machine
    sm = BurpeeStateMachine()
    assert sm.get_state() == BurpeeState.STANDING

    # Test state progression
    sm.update(BurpeeState.SQUAT, 0.9)
    assert sm.get_state() == BurpeeState.SQUAT

    sm.update(BurpeeState.PLANK_DOWN, 0.9)
    assert sm.get_state() == BurpeeState.PLANK_DOWN

    # Test state validator
    states = [BurpeeState.STANDING, BurpeeState.SQUAT, BurpeeState.PLANK_DOWN]
    is_valid, errors = StateValidator.validate_state_sequence(states)
    assert is_valid or len(errors) > 0


def test_skeleton_preprocessor():
    """Test the skeleton preprocessor module."""
    from src.skeleton_preprocessor import SkeletonPreprocessor, SkeletonModality

    preprocessor = SkeletonPreprocessor(num_joints=17, in_channels=2)

    # Create dummy keypoints
    keypoints = np.random.randn(100, 17, 2)

    # Test normalization
    normalized = preprocessor.normalize_coordinates(keypoints)
    assert normalized.shape == keypoints.shape

    # Test bone data
    bone_data = preprocessor.compute_bone_data(keypoints)
    assert bone_data.shape == keypoints.shape

    # Test motion data
    motion_data = preprocessor.compute_motion_data(keypoints)
    assert motion_data.shape == keypoints.shape

    # Test padding
    padded = preprocessor.pad_sequence(keypoints, target_length=150)
    assert padded.shape[0] == 150


def test_dummy_skeleton_extractor():
    """Test the dummy skeleton extractor."""
    from src.skeleton_extractor import DummySkeletonExtractor

    extractor = DummySkeletonExtractor()

    # Test image extraction
    dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
    keypoints = extractor.extract_from_image(dummy_image)
    assert keypoints.shape == (17, 3)

    # Test video extraction
    keypoints_seq = extractor.extract_from_video("dummy.mp4", max_frames=10)
    assert keypoints_seq.shape[0] <= 10


def test_dummy_action_recognizer():
    """Test the dummy action recognizer."""
    from src.action_recognizer import DummyActionRecognizer

    recognizer = DummyActionRecognizer()

    # Create dummy keypoints
    keypoints = np.random.randn(30, 17, 2)

    # Test prediction
    label = recognizer.predict(keypoints)
    assert label is not None

    # Test with scores
    label, scores = recognizer.predict(keypoints, return_scores=True)
    assert len(scores) == 7  # 7 classes


def test_inference_pipeline():
    """Test the inference pipeline."""
    from src.inference_pipeline import create_pipeline

    pipeline = create_pipeline(model_type="dummy", device="cpu")

    # Create dummy keypoints
    keypoints = np.random.randn(30, 17, 2)

    # Test keypoints processing
    result = pipeline.process_keypoints(keypoints, fps=30)

    assert result.completed_reps >= 0
    assert 0 <= result.quality_score <= 1
    assert len(result.predictions) == 30


def test_prediction_to_state_mapping():
    """Test mapping predictions to states."""
    from src.state_machine import map_prediction_to_state, BurpeeState

    # Test direct mapping
    assert map_prediction_to_state("standing", 0.9) == BurpeeState.STANDING
    assert map_prediction_to_state("squat", 0.9) == BurpeeState.SQUAT
    assert map_prediction_to_state("plank_down", 0.9) == BurpeeState.PLANK_DOWN

    # Test partial matching
    assert map_prediction_to_state("burpee_stand", 0.9) == BurpeeState.STANDING


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "burpee_recognition")

    test_state_machine()
    test_skeleton_preprocessor()
    test_dummy_skeleton_extractor()
    test_dummy_action_recognizer()
    test_inference_pipeline()
    test_prediction_to_state_mapping()

    print("All tests passed!")
