"""
Burpee State Machine Module

This module implements a finite state machine for tracking and validating
burpee exercise movements through 7 distinct phases.

The state machine ensures:
1. Proper sequence of states (no skipping phases)
2. Minimum duration constraints for each phase
3. Complete burpee cycle detection
4. Quality assessment of the exercise
"""

from enum import Enum
from dataclasses import dataclass
from typing import List, Optional, Tuple
from collections import deque


class BurpeeState(Enum):
    """
    Enumeration of all possible states in a burpee exercise.

    States are ordered to reflect the natural progression of a burpee:
    1. STANDING - Initial standing position
    2. SQUAT - Squat down with hands on ground
    3. PLANK_DOWN - Kick feet back to plank position (lowering phase)
    4. PLANK_UP - Plank position (rising phase after push-up)
    5. JUMP_FORWARD - Jump feet forward to squat position
    6. STAND_UP - Return to standing position
    7. COMPLETE - Full burpee cycle completed
    """

    STANDING = "standing"
    SQUAT = "squat"
    PLANK_DOWN = "plank_down"
    PLANK_UP = "plank_up"
    JUMP_FORWARD = "jump_forward"
    STAND_UP = "stand_up"
    COMPLETE = "complete"

    @classmethod
    def get_next_state(cls, current_state: 'BurpeeState') -> Optional['BurpeeState']:
        """Get the expected next state in the burpee sequence."""
        state_sequence = [
            cls.STANDING,
            cls.SQUAT,
            cls.PLANK_DOWN,
            cls.PLANK_UP,
            cls.JUMP_FORWARD,
            cls.STAND_UP,
            cls.COMPLETE
        ]
        try:
            idx = state_sequence.index(current_state)
            if idx < len(state_sequence) - 1:
                return state_sequence[idx + 1]
        except ValueError:
            pass
        return None

    @classmethod
    def get_state_index(cls, state: 'BurpeeState') -> int:
        """Get the index of a state in the sequence (0-6)."""
        state_sequence = [
            cls.STANDING,
            cls.SQUAT,
            cls.PLANK_DOWN,
            cls.PLANK_UP,
            cls.JUMP_FORWARD,
            cls.STAND_UP,
            cls.COMPLETE
        ]
        return state_sequence.index(state)


@dataclass
class StateTransition:
    """Represents a single state transition event."""
    from_state: BurpeeState
    to_state: BurpeeState
    frame_index: int
    confidence: float
    keypoints: Optional[List[Tuple[float, float]]] = None


class BurpeeStateMachine:
    """
    State machine for tracking burpee exercise progression.

    Features:
    - Validates state transitions follow proper sequence
    - Tracks timing of each phase
    - Handles frame-by-frame predictions
    - Assesses exercise quality
    - Detects incomplete or incorrect sequences
    """

    # Minimum frames required for each state (at 30fps)
    MIN_STATE_FRAMES = {
        BurpeeState.STANDING: 5,
        BurpeeState.SQUAT: 5,
        BurpeeState.PLANK_DOWN: 8,
        BurpeeState.PLANK_UP: 5,
        BurpeeState.JUMP_FORWARD: 5,
        BurpeeState.STAND_UP: 5,
    }

    # Confidence threshold for state transition
    CONFIDENCE_THRESHOLD = 0.5

    def __init__(self, state_history_size: int = 30):
        """
        Initialize the state machine.

        Args:
            state_history_size: Number of frames to keep in history for smoothing
        """
        self.current_state = BurpeeState.STANDING
        self.previous_state = BurpeeState.STANDING
        self.state_start_frame = 0
        self.current_frame = 0
        self.state_durations = {state: [] for state in BurpeeState}
        self.transitions: List[StateTransition] = []
        self.completed_reps = 0
        self.incomplete_reps = 0

        # For smoothing predictions
        self._state_history = deque(maxlen=state_history_size)
        self._prediction_history = deque(maxlen=state_history_size)

        # Quality metrics
        self._smoothness_scores = []
        self._consistency_scores = []

    def reset(self):
        """Reset the state machine to initial conditions."""
        self.current_state = BurpeeState.STANDING
        self.previous_state = BurpeeState.STANDING
        self.state_start_frame = 0
        self.current_frame = 0
        self.state_durations = {state: [] for state in BurpeeState}
        self.transitions = []
        self.completed_reps = 0
        self.incomplete_reps = 0
        self._state_history.clear()
        self._prediction_history.clear()
        self._smoothness_scores = []
        self._consistency_scores = []

    def update(self, predicted_state: BurpeeState, confidence: float = 1.0,
               keypoints: Optional[List[Tuple[float, float]]] = None) -> BurpeeState:
        """
        Update the state machine with a new prediction.

        Args:
            predicted_state: The predicted state for current frame
            confidence: Confidence score of the prediction (0-1)
            keypoints: Optional keypoint coordinates for quality assessment

        Returns:
            The actual current state after processing
        """
        self.current_frame += 1
        self._prediction_history.append((predicted_state, confidence))

        # Apply smoothing before state transition
        smoothed_state = self._smooth_prediction(predicted_state, confidence)

        # Check if we should transition
        if self._should_transition(smoothed_state, confidence):
            self._transition_to(smoothed_state, confidence, keypoints)

        return self.current_state

    def _smooth_prediction(self, predicted_state: BurpeeState,
                          confidence: float) -> BurpeeState:
        """
        Apply temporal smoothing to predictions to reduce jitter.

        Args:
            predicted_state: The raw predicted state
            confidence: Prediction confidence

        Returns:
            The smoothed state
        """
        self._state_history.append(predicted_state)

        if len(self._state_history) < self._state_history.maxlen // 2:
            return predicted_state

        # Use majority voting with confidence weighting
        state_votes = {}
        for i, (state, conf) in enumerate(zip(
            self._state_history,
            [conf for _, conf in self._prediction_history]
        )):
            # Recent frames get higher weight
            weight = conf * (1 + i / len(self._state_history))
            state_votes[state] = state_votes.get(state, 0) + weight

        return max(state_votes, key=state_votes.get)

    def _should_transition(self, predicted_state: BurpeeState,
                          confidence: float) -> bool:
        """
        Determine if a state transition should occur.

        Args:
            predicted_state: The predicted new state
            confidence: Prediction confidence

        Returns:
            True if transition should occur
        """
        # No transition if staying in same state
        if predicted_state == self.current_state:
            return False

        # Check confidence threshold
        if confidence < self.CONFIDENCE_THRESHOLD:
            return False

        # Check minimum state duration
        current_duration = self.current_frame - self.state_start_frame
        min_duration = self.MIN_STATE_FRAMES.get(self.current_state, 0)

        if current_duration < min_duration:
            # Allow backward transitions (correction) but not premature forward
            if self._is_backward_transition(predicted_state):
                return True
            return False

        # Validate transition is legal
        if not self._is_valid_transition(predicted_state):
            return False

        return True

    def _is_backward_transition(self, target_state: BurpeeState) -> bool:
        """Check if transition is backward in the sequence."""
        current_idx = BurpeeState.get_state_index(self.current_state)
        target_idx = BurpeeState.get_state_index(target_state)
        return target_idx < current_idx

    def _is_valid_transition(self, target_state: BurpeeState) -> bool:
        """
        Validate that a transition follows the burpee sequence.

        Allows:
        - Forward progression (e.g., STANDING -> SQUAT)
        - Self-correction (backward one step)
        - Loop back from COMPLETE to STANDING

        Disallows:
        - Skipping multiple states
        - Invalid state jumps
        """
        current_idx = BurpeeState.get_state_index(self.current_state)
        target_idx = BurpeeState.get_state_index(target_state)

        # Same state - no transition needed
        if current_idx == target_idx:
            return True

        # Forward progression - must be to next state
        if target_idx == current_idx + 1:
            return True

        # Allow backward transition of at most one step (correction)
        if target_idx == current_idx - 1:
            return True

        # From COMPLETE, can only go to STANDING (new rep)
        if self.current_state == BurpeeState.COMPLETE:
            return target_state == BurpeeState.STANDING

        return False

    def _transition_to(self, new_state: BurpeeState, confidence: float,
                      keypoints: Optional[List[Tuple[float, float]]] = None):
        """
        Perform a state transition.

        Args:
            new_state: The state to transition to
            confidence: Transition confidence
            keypoints: Optional keypoint data
        """
        # Record duration of previous state
        duration = self.current_frame - self.state_start_frame
        if self.current_state != BurpeeState.COMPLETE:
            self.state_durations[self.current_state].append(duration)

        # Handle completion of a rep
        if self.current_state == BurpeeState.STAND_UP and new_state == BurpeeState.COMPLETE:
            self.completed_reps += 1

        # Record transition
        transition = StateTransition(
            from_state=self.current_state,
            to_state=new_state,
            frame_index=self.current_frame,
            confidence=confidence,
            keypoints=keypoints
        )
        self.transitions.append(transition)

        # Update state
        self.previous_state = self.current_state
        self.current_state = new_state
        self.state_start_frame = self.current_frame

        # Calculate quality metrics
        self._update_quality_metrics(transition)

        # Reset to STANDING after COMPLETE (ready for next rep)
        if new_state == BurpeeState.COMPLETE:
            # Wait a bit before resetting
            if len(self._state_history) > 0:
                self._state_history.clear()
                self.current_state = BurpeeState.STANDING
                self.state_start_frame = self.current_frame

    def _update_quality_metrics(self, transition: StateTransition):
        """Update quality metrics based on transitions."""
        # Smoothness: measure how much state jumps occur
        if len(self.transitions) > 1:
            prev_transition = self.transitions[-2]
            if (transition.to_state != BurpeeState.get_next_state(prev_transition.to_state) and
                transition.to_state != prev_transition.to_state):
                # Penalty for irregular transitions
                self._smoothness_scores.append(0.5)
            else:
                self._smoothness_scores.append(1.0)

        # Consistency: based on prediction confidence
        self._consistency_scores.append(transition.confidence)

    def get_state(self) -> BurpeeState:
        """Get the current state."""
        return self.current_state

    def get_state_progress(self) -> float:
        """
        Get progress through the current burpee (0-1).

        Returns:
            Progress value from 0.0 (STANDING) to 1.0 (COMPLETE)
        """
        state_idx = BurpeeState.get_state_index(self.current_state)
        max_idx = len(BurpeeState) - 1  # Exclude COMPLETE
        return min(state_idx / max_idx, 1.0)

    def is_complete(self) -> bool:
        """Check if a full burpee has been completed."""
        return self.current_state == BurpeeState.COMPLETE

    def get_quality_score(self) -> float:
        """
        Calculate overall exercise quality score.

        Returns:
            Quality score from 0.0 to 1.0
        """
        if not self._smoothness_scores:
            return 0.0

        smoothness = sum(self._smoothness_scores) / len(self._smoothness_scores)
        consistency = sum(self._consistency_scores) / len(self._consistency_scores)

        # Weighted average
        return 0.4 * smoothness + 0.6 * consistency

    def get_state_summary(self) -> dict:
        """
        Get a summary of the state machine status.

        Returns:
            Dictionary containing current state, progress, reps, etc.
        """
        return {
            "current_state": self.current_state.value,
            "previous_state": self.previous_state.value,
            "state_progress": self.get_state_progress(),
            "completed_reps": self.completed_reps,
            "incomplete_reps": self.incomplete_reps,
            "current_frame": self.current_frame,
            "quality_score": self.get_quality_score(),
            "total_transitions": len(self.transitions),
        }

    def get_state_sequence(self) -> List[str]:
        """
        Get the sequence of states visited.

        Returns:
            List of state names in order
        """
        sequence = [BurpeeState.STANDING.value]
        for t in self.transitions:
            sequence.append(t.to_state.value)
        return sequence


class StateValidator:
    """
    Validator for checking burpee exercise correctness.

    Provides validation rules and quality checks for burpee form.
    """

    @staticmethod
    def validate_state_sequence(states: List[BurpeeState]) -> Tuple[bool, List[str]]:
        """
        Validate a complete state sequence.

        Args:
            states: List of states in order

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        if not states:
            errors.append("Empty state sequence")
            return False, errors

        # Check if starts with STANDING
        if states[0] != BurpeeState.STANDING:
            errors.append(f"Sequence must start with STANDING, got {states[0].value}")

        # Check proper progression
        for i in range(len(states) - 1):
            current = states[i]
            next_state = states[i + 1]
            expected = BurpeeState.get_next_state(current)

            if expected and next_state != expected:
                # Allow some flexibility (backward correction)
                if BurpeeState.get_state_index(next_state) > BurpeeState.get_state_index(current):
                    errors.append(
                        f"State {i}: {current.value} -> {next_state.value}, "
                        f"expected {expected.value if expected else 'any'}"
                    )

        # Check if ends with COMPLETE or STAND_UP
        last = states[-1]
        if last not in [BurpeeState.COMPLETE, BurpeeState.STAND_UP, BurpeeState.STANDING]:
            errors.append(f"Sequence ends in unexpected state: {last.value}")

        return len(errors) == 0, errors

    @staticmethod
    def count_complete_reps(transitions: List[StateTransition]) -> int:
        """
        Count complete burpee repetitions from transitions.

        Args:
            transitions: List of state transitions

        Returns:
            Number of complete burpees
        """
        count = 0
        for t in transitions:
            if t.to_state == BurpeeState.COMPLETE:
                count += 1
        return count

    @staticmethod
    def detect_issues(state_machine: BurpeeStateMachine) -> List[str]:
        """
        Detect common issues in burpee execution.

        Args:
            state_machine: The state machine to analyze

        Returns:
            List of detected issues
        """
        issues = []

        # Check for skipped states
        visited = set(t.to_state for t in state_machine.transitions)
        visited.add(BurpeeState.STANDING)

        expected_states = set(BurpeeState) - {BurpeeState.COMPLETE}
        missing = expected_states - visited

        if missing:
            issues.append(f"Skipped states: {[s.value for s in missing]}")

        # Check for rapid state changes (indicates prediction issues)
        if len(state_machine.transitions) > 0:
            rapid_changes = 0
            for i in range(1, len(state_machine.transitions)):
                frame_diff = (state_machine.transitions[i].frame_index -
                             state_machine.transitions[i-1].frame_index)
                if frame_diff < 5:
                    rapid_changes += 1

            if rapid_changes > 3:
                issues.append(f"Too many rapid state changes: {rapid_changes}")

        # Check quality score
        quality = state_machine.get_quality_score()
        if quality < 0.6:
            issues.append(f"Low quality score: {quality:.2f}")

        return issues


def map_prediction_to_state(action_label: str, confidence: float) -> BurpeeState:
    """
    Map action recognition predictions to burpee states.

    Args:
        action_label: The predicted action label
        confidence: Prediction confidence

    Returns:
        Corresponding BurpeeState
    """
    # Direct mapping for state-specific predictions
    state_mapping = {
        "standing": BurpeeState.STANDING,
        "squat": BurpeeState.SQUAT,
        "plank_down": BurpeeState.PLANK_DOWN,
        "plank_up": BurpeeState.PLANK_UP,
        "jump_forward": BurpeeState.JUMP_FORWARD,
        "stand_up": BurpeeState.STAND_UP,
        "complete": BurpeeState.COMPLETE,

        # Alternative label names
        "burpee_stand": BurpeeState.STANDING,
        "burpee_squat": BurpeeState.SQUAT,
        "burpee_plank": BurpeeState.PLANK_DOWN,
        "burpee_pushup": BurpeeState.PLANK_UP,
        "burpee_jump": BurpeeState.JUMP_FORWARD,
        "burpee_rise": BurpeeState.STAND_UP,
    }

    label_lower = action_label.lower().strip()

    # Try exact match first
    if label_lower in state_mapping:
        return state_mapping[label_lower]

    # Try partial match
    for key, state in state_mapping.items():
        if key in label_lower or label_lower in key:
            return state

    # Default to current state if no match
    return BurpeeState.STANDING
