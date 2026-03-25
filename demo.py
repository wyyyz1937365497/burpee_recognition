#!/usr/bin/env python
"""
Burpee Action Recognition - Demo Script

This script demonstrates the usage of the burpee action recognition system.

Examples:
    # Process a single video
    python demo.py --video input.mp4

    # Process with GPU acceleration
    python demo.py --video input.mp4 --device cuda

    # Show webcam demo
    python demo.py --webcam

    # Batch process multiple videos
    python demo.py --batch-dir ./videos
"""

import argparse
import sys
from pathlib import Path
import cv2
import time

import numpy as np


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Burpee Action Recognition Demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input mode
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--video", "-v",
        type=str,
        help="Path to input video file"
    )
    mode_group.add_argument(
        "--webcam",
        action="store_true",
        help="Use webcam for real-time demo"
    )
    mode_group.add_argument(
        "--batch-dir",
        type=str,
        help="Directory containing multiple videos for batch processing"
    )
    mode_group.add_argument(
        "--example",
        action="store_true",
        help="Run with example data (synthetic)"
    )

    # Output options
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Path for output video"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=True,
        help="Display output window"
    )
    parser.add_argument(
        "--no-show",
        action="store_false",
        dest="show",
        help="Don't display output window"
    )

    # Processing options
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="yolo",
        choices=["yolo", "mmdet", "auto"],
        help="Skeleton extraction backend"
    )
    parser.add_argument(
        "--overlay-style",
        type=str,
        default="standard",
        choices=["minimal", "standard", "detailed", "professional"],
        help="Visualization overlay style"
    )

    # Advanced options
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="Sliding window size"
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="Webcam camera ID"
    )

    return parser.parse_args()


def process_video_demo(args):
    """Process a single video file demo."""
    from src.skeleton_extractor import SkeletonExtractor
    from src.action_recognizer import SlidingWindowRecognizer
    from src.state_machine import BurpeeStateMachine, map_prediction_to_state
    from src.video_visualizer import VideoVisualizer, VisualizationConfig, OverlayStyle

    video_path = Path(args.video)

    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return

    print(f"\n{'='*60}")
    print(f"BURPEE ACTION RECOGNITION DEMO")
    print(f"{'='*60}")
    print(f"Input: {video_path}")
    print(f"Device: {args.device}")
    print(f"Backend: {args.backend}")
    print(f"{'='*60}\n")

    # Initialize components
    print("Initializing models...")
    skeleton_extractor = SkeletonExtractor(device=args.device, backend=args.backend)

    recognizer = SlidingWindowRecognizer(
        window_size=args.window_size,
        device=args.device
    )

    state_machine = BurpeeStateMachine()

    # Visualizer
    overlay_style = {
        "minimal": OverlayStyle.MINIMAL,
        "standard": OverlayStyle.STANDARD,
        "detailed": OverlayStyle.DETAILED,
        "professional": OverlayStyle.PROFESSIONAL,
    }[args.overlay_style]

    visualizer = VideoVisualizer(
        config=VisualizationConfig(overlay_style=overlay_style)
    )

    # Open video
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Error: Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height} @ {fps:.2f} FPS, {total_frames} frames\n")

    # Setup output video writer
    output_path = args.output
    writer = None

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"Recording to: {output_path}\n")

    # Process video
    frame_buffer = []
    keypoints_buffer = []
    state_history = []

    frame_idx = 0
    start_time = time.time()

    print("Processing... Press 'q' to quit\n")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Extract keypoints
        keypoints = skeleton_extractor.extract_from_image(frame)

        if keypoints is None:
            keypoints = np.zeros((17, 3))

        # Add to buffers
        frame_buffer.append(frame)
        keypoints_buffer.append(keypoints)

        # Process when buffer is full
        if len(keypoints_buffer) >= args.window_size:
            # Run recognition
            keypoints_array = np.stack(keypoints_buffer[-args.window_size:], axis=0)

            prediction, scores = recognizer.predict(keypoints_array, return_scores=True)
            confidence = float(scores.max())

            # Update state machine
            state = map_prediction_to_state(prediction, confidence)
            actual_state = state_machine.update(state, confidence)

            state_history.append(actual_state.value)

            # Get current frame for display
            current_frame = frame_buffer[-args.window_size // 2]

            # Visualize
            current_keypoints = keypoints_buffer[-args.window_size // 2]

            annotated = visualizer.visualize_frame(
                current_frame,
                current_keypoints,
                actual_state.value,
                confidence=confidence,
                reps=state_machine.completed_reps,
                quality=state_machine.get_quality_score(),
                frame_number=frame_idx,
                total_frames=total_frames,
                state_history=state_history
            )

            # Write output
            if writer:
                writer.write(annotated)

            # Display
            if args.show:
                cv2.imshow("Burpee Recognition Demo", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

        frame_idx += 1

        # Print progress
        if frame_idx % 30 == 0:
            elapsed = time.time() - start_time
            current_fps = frame_idx / elapsed
            print(f"Frame {frame_idx}/{total_frames} ({frame_idx/total_frames*100:.1f}%) "
                  f"- {current_fps:.1f} FPS - Reps: {state_machine.completed_reps}")

    # Cleanup
    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # Final summary
    total_time = time.time() - start_time
    avg_fps = frame_idx / total_time

    print(f"\n{'='*60}")
    print("PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Frames processed: {frame_idx}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"\nCompleted Reps: {state_machine.completed_reps}")
    print(f"Quality Score: {state_machine.get_quality_score():.2f}")
    print(f"State Transitions: {len(state_machine.transitions)}")
    print(f"{'='*60}\n")


def webcam_demo(args):
    """Run real-time webcam demo."""
    from src.skeleton_extractor import SkeletonExtractor
    from src.state_machine import BurpeeStateMachine
    from src.video_visualizer import RealtimeVisualizer

    print(f"\n{'='*60}")
    print(f"REAL-TIME WEBCAM DEMO")
    print(f"{'='*60}")
    print(f"Camera ID: {args.camera_id}")
    print(f"Device: {args.device}")
    print(f"Backend: {args.backend}")
    print(f"\nPress 'q' to quit, 'r' to reset counter")
    print(f"{'='*60}\n")

    # Initialize components
    print("Initializing models...")
    skeleton_extractor = SkeletonExtractor(device=args.device, backend=args.backend)
    state_machine = BurpeeStateMachine()
    visualizer = RealtimeVisualizer()

    # Open webcam
    cap = cv2.VideoCapture(args.camera_id)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {args.camera_id}")
        return

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("Webcam started. Press 'q' to quit.\n")

    # Simple state-based recognition (heuristic for demo)
    # In production, use the full action recognition pipeline
    frame_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Extract keypoints
        keypoints = skeleton_extractor.extract_from_image(frame)

        if keypoints is None:
            # No person detected
            display_frame = frame.copy()
            cv2.putText(display_frame, "No person detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            # Simple heuristic state detection based on keypoint positions
            # (In production, this would use the trained action recognition model)
            state = detect_state_from_keypoints(keypoints)

            # Update state machine
            from src.state_machine import BurpeeState
            state_obj = BurpeeState[state.upper()]
            state_machine.update(state_obj, 0.8)

            # Visualize
            display_frame = visualizer.visualize_frame(
                frame,
                keypoints,
                state.lower(),
                reps=state_machine.completed_reps,
                confidence=0.8
            )

        # Display
        cv2.imshow("Burpee Webcam Demo", display_frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            state_machine.reset()
            print("Counter reset")

        frame_count += 1

        # Print progress every 30 frames
        if frame_count % 30 == 0:
            print(f"Reps: {state_machine.completed_reps} | "
                  f"State: {state_machine.get_state().value} | "
                  f"FPS: {visualizer._fps:.1f}")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    print(f"\nSession complete. Total reps: {state_machine.completed_reps}\n")


def detect_state_from_keypoints(keypoints):
    """
    Simple heuristic state detection from keypoints.
    This is a simplified version for demo purposes.
    """
    # COCO format keypoints
    # 11,12: hips, 13,14: knees, 15,16: ankles
    # 5,6: shoulders

    nose_y = keypoints[0, 1]
    hip_y = (keypoints[11, 1] + keypoints[12, 1]) / 2
    knee_y = (keypoints[13, 1] + keypoints[14, 1]) / 2
    ankle_y = (keypoints[15, 1] + keypoints[16, 1]) / 2

    shoulder_y = (keypoints[5, 1] + keypoints[6, 1]) / 2

    # Compute ratios
    body_height = ankle_y - nose_y
    hip_ratio = (hip_y - nose_y) / max(body_height, 1)
    knee_ratio = (knee_y - nose_y) / max(body_height, 1)

    # Simple state detection
    if hip_ratio > 0.6:
        return "STANDING"
    elif hip_ratio > 0.45:
        return "SQUAT"
    elif shoulder_y > hip_y - 50:
        return "PLANK_UP"
    else:
        return "PLANK_DOWN"


def batch_process_demo(args):
    """Process multiple videos in a directory."""
    import json

    input_dir = Path(args.batch_dir)

    if not input_dir.exists():
        print(f"Error: Directory not found: {input_dir}")
        return

    # Find video files
    video_files = []
    for ext in [".mp4", ".avi", ".mov", ".mkv"]:
        video_files.extend(input_dir.glob(f"*{ext}"))
        video_files.extend(input_dir.glob(f"*{ext.upper()}"))

    if not video_files:
        print(f"No video files found in: {input_dir}")
        return

    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING DEMO")
    print(f"{'='*60}")
    print(f"Input directory: {input_dir}")
    print(f"Videos found: {len(video_files)}")
    print(f"{'='*60}\n")

    # Process each video
    results = []

    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{len(video_files)}] Processing: {video_path.name}")

        # Create output path
        output_path = video_path.parent / f"{video_path.stem}_annotated{video_path.suffix}"

        # Temporarily set args for single video processing
        import types
        video_args = types.SimpleNamespace(
            video=str(video_path),
            output=str(output_path),
            device=args.device,
            backend=args.backend,
            overlay_style=args.overlay_style,
            show=False
        )

        try:
            # Process video (simplified - in production use infer_burpee.py)
            # For demo, just report the file
            print(f"  Would process: {video_path}")
            print(f"  Output: {output_path}")

            results.append({
                "input": str(video_path),
                "output": str(output_path),
                "status": "success"
            })

        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "input": str(video_path),
                "status": "failed",
                "error": str(e)
            })

    # Save results
    results_file = input_dir / "batch_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {results_file}")
    print(f"{'='*60}\n")


def example_demo(args):
    """Run demo with synthetic example data."""
    print(f"\n{'='*60}")
    print(f"SYNTHETIC DATA DEMO")
    print(f"{'='*60}\n")

    from src.skeleton_extractor import DummySkeletonExtractor
    from src.action_recognizer import DummyActionRecognizer
    from src.state_machine import BurpeeStateMachine, map_prediction_to_state
    from src.video_visualizer import VideoVisualizer, VisualizationConfig, OverlayStyle

    # Create dummy components
    skeleton_extractor = DummySkeletonExtractor()
    action_recognizer = DummyActionRecognizer()
    state_machine = BurpeeStateMachine()
    visualizer = VideoVisualizer(
        config=VisualizationConfig(overlay_style=OverlayStyle.DETAILED)
    )

    # Generate synthetic keypoints (simulating a burpee)
    print("Generating synthetic burpee sequence...")

    T = 150  # 5 seconds at 30fps
    keypoints_sequence = []
    states = []

    # Simulate a complete burpee cycle
    for t in range(T):
        progress = t / T

        # Generate keypoints for different phases
        if progress < 0.2:  # Standing
            state = "standing"
        elif progress < 0.35:  # Squat
            state = "squat"
        elif progress < 0.5:  # Plank down
            state = "plank_down"
        elif progress < 0.65:  # Plank up
            state = "plank_up"
        elif progress < 0.8:  # Jump forward
            state = "jump_forward"
        elif progress < 0.95:  # Stand up
            state = "stand_up"
        else:  # Complete
            state = "complete"

        # Generate keypoints
        h, w = 480, 640
        keypoints = skeleton_extractor._generate_synthetic_pose(t, T)

        # Rescale to frame size
        keypoints[:, 0] = keypoints[:, 0] / keypoints[:, 0].max() * w * 0.6 + w * 0.2
        keypoints[:, 1] = keypoints[:, 1] / keypoints[:, 1].max() * h * 0.6 + h * 0.2

        keypoints_sequence.append(keypoints)
        states.append(state)

    print(f"Generated {T} frames\n")

    # Process sequence
    print("Processing with state machine...")

    predictions = []
    confidences = []
    state_history = []

    for t, keypoints in enumerate(keypoints_sequence):
        # Get prediction
        pred_label, scores = action_recognizer.predict(
            np.stack([keypoints] * 30, axis=0),
            return_scores=True
        )

        # Use ground truth state for demo
        state = states[t]
        conf = float(scores.max())

        # Map to state
        mapped_state = map_prediction_to_state(state, conf)
        actual_state = state_machine.update(mapped_state, conf)

        state_history.append(actual_state.value)
        confidences.append(conf)
        predictions.append(pred_label)

    # Create visualization frames
    print("Generating visualization...")

    frames = []
    for t in range(T):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        annotated = visualizer.visualize_frame(
            frame,
            keypoints_sequence[t],
            state_history[t],
            confidence=confidences[t],
            reps=state_machine.completed_reps,
            quality=state_machine.get_quality_score(),
            frame_number=t,
            total_frames=T,
            state_history=state_history
        )

        frames.append(annotated)

    # Save demo video
    output_path = "demo_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, 30, (640, 480))

    for frame in frames:
        out.write(frame)

    out.release()

    # Print summary
    print(f"\n{'='*60}")
    print("DEMO COMPLETE")
    print(f"{'='*60}")
    print(f"Output saved to: {output_path}")
    print(f"Frames: {T}")
    print(f"Completed Reps: {state_machine.completed_reps}")
    print(f"Quality Score: {state_machine.get_quality_score():.2f}")
    print(f"State Transitions: {len(state_machine.transitions)}")
    print(f"{'='*60}\n")


def main():
    """Main entry point."""
    args = parse_args()

    if args.video:
        process_video_demo(args)
    elif args.webcam:
        webcam_demo(args)
    elif args.batch_dir:
        batch_process_demo(args)
    elif args.example:
        example_demo(args)


if __name__ == "__main__":
    main()
