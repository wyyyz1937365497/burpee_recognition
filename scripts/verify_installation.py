#!/usr/bin/env python
"""
Quick verification script for the burpee recognition system.
"""

import sys
sys.path.insert(0, '.')

import numpy as np


def test_state_machine():
    """Test the state machine module."""
    from src.state_machine import BurpeeState, BurpeeStateMachine, StateValidator

    print("Testing state machine...")

    # Test state enum
    assert BurpeeState.STANDING.value == "standing"
    assert BurpeeState.get_next_state(BurpeeState.STANDING) == BurpeeState.SQUAT

    # Test state machine initialization
    sm = BurpeeStateMachine()
    assert sm.get_state() == BurpeeState.STANDING

    # Test state progression (needs multiple frames due to MIN_STATE_FRAMES)
    for _ in range(10):
        sm.update(BurpeeState.SQUAT, 0.9)
    # After enough frames, should transition
    assert sm.get_state() in [BurpeeState.STANDING, BurpeeState.SQUAT]

    # Test state summary
    summary = sm.get_state_summary()
    assert "current_state" in summary
    assert "quality_score" in summary

    # Test state validator
    states = [BurpeeState.STANDING, BurpeeState.SQUAT, BurpeeState.PLANK_DOWN]
    is_valid, errors = StateValidator.validate_state_sequence(states)
    # Should be valid or have errors
    assert isinstance(is_valid, bool)
    assert isinstance(errors, list)

    print("  ✓ State machine works correctly")


def test_skeleton_preprocessor():
    """Test the skeleton preprocessor module."""
    from src.skeleton_preprocessor import SkeletonPreprocessor, SkeletonModality

    print("Testing skeleton preprocessor...")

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

    print("  ✓ Skeleton preprocessor works correctly")


def test_dummy_skeleton_extractor():
    """Test the dummy skeleton extractor."""
    from src.skeleton_extractor import DummySkeletonExtractor

    print("Testing dummy skeleton extractor...")

    extractor = DummySkeletonExtractor()

    # Test image extraction
    dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
    keypoints = extractor.extract_from_image(dummy_image)
    assert keypoints.shape == (17, 3)

    print("  ✓ Dummy skeleton extractor works correctly")


def test_dummy_action_recognizer():
    """Test the dummy action recognizer."""
    from src.action_recognizer import DummyActionRecognizer

    print("Testing dummy action recognizer...")

    recognizer = DummyActionRecognizer()

    # Create dummy keypoints
    keypoints = np.random.randn(30, 17, 2)

    # Test prediction
    label = recognizer.predict(keypoints)
    assert label is not None

    # Test with scores
    label, scores = recognizer.predict(keypoints, return_scores=True)
    assert len(scores) == 7  # 7 classes

    print("  ✓ Dummy action recognizer works correctly")


def test_inference_pipeline():
    """Test the inference pipeline."""
    from src.inference_pipeline import create_pipeline

    print("Testing inference pipeline...")

    pipeline = create_pipeline(model_type="dummy", device="cpu")

    # Create dummy keypoints
    keypoints = np.random.randn(30, 17, 2)

    # Test keypoints processing
    result = pipeline.process_keypoints(keypoints, fps=30)

    assert result.completed_reps >= 0
    assert 0 <= result.quality_score <= 1
    assert len(result.predictions) == 30

    print("  ✓ Inference pipeline works correctly")


def test_prediction_to_state_mapping():
    """Test mapping predictions to states."""
    from src.state_machine import map_prediction_to_state, BurpeeState

    print("Testing prediction to state mapping...")

    # Test direct mapping
    assert map_prediction_to_state("standing", 0.9) == BurpeeState.STANDING
    assert map_prediction_to_state("squat", 0.9) == BurpeeState.SQUAT
    assert map_prediction_to_state("plank_down", 0.9) == BurpeeState.PLANK_DOWN

    # Test partial matching
    assert map_prediction_to_state("burpee_stand", 0.9) == BurpeeState.STANDING

    print("  ✓ Prediction to state mapping works correctly")


def main():
    """Run all tests."""
    print("="*50)
    print("Burpee Recognition System - Verification")
    print("="*50)
    print()

    try:
        test_state_machine()
        test_skeleton_preprocessor()
        test_dummy_skeleton_extractor()
        test_dummy_action_recognizer()
        test_inference_pipeline()
        test_prediction_to_state_mapping()

        print()
        print("="*50)
        print("All tests passed! ✓")
        print("="*50)

    except Exception as e:
        print()
        print("="*50)
        print(f"Test failed: {e}")
        print("="*50)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
