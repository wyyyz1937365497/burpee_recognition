#!/usr/bin/env python
"""
Burpee Action Recognition - Main Inference Script

This script provides a unified interface for burpee action recognition from videos.
It integrates YOLOv8-Pose for skeleton extraction, MMAction2 for action recognition,
and a state machine for validating exercise form.

Usage:
    python infer_burpee.py --input video.mp4 --output result.mp4
    python infer_burpee.py --input-dir ./videos --output-dir ./results
    python infer_burpee.py --input video.mp4 --device cuda --window-size 24

Output:
    - Annotated video with skeleton, states, and metrics
    - JSON file with detailed results
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
import time

import numpy as np


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Burpee Action Recognition Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input/Output
    parser.add_argument(
        "--input", "-i",
        type=str,
        help="Path to input video file"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        help="Directory containing input videos (for batch processing)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Path for output annotated video"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Directory for output files"
    )
    parser.add_argument(
        "--json-output",
        type=str,
        help="Path for JSON results file"
    )

    # Model settings
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "cuda:0", "cuda:1"],
        help="Device to run inference on"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["yolo", "mmdet", "auto"],
        help="Skeleton extraction backend"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="2s-agcn",
        choices=["stgcn", "agcn", "2s-agcn"],
        help="Action recognition model type"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to model config file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Path to model checkpoint file"
    )

    # Inference settings
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="Sliding window size for inference"
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="Stride for sliding window"
    )
    parser.add_argument(
        "--fps",
        type=int,
        help="Target FPS for processing (default: original video FPS)"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Maximum number of frames to process"
    )

    # Visualization settings
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=True,
        help="Generate annotated output video"
    )
    parser.add_argument(
        "--no-visualize",
        action="store_false",
        dest="visualize",
        help="Skip video visualization"
    )
    parser.add_argument(
        "--overlay-style",
        type=str,
        default="standard",
        choices=["minimal", "standard", "detailed", "professional"],
        help="Visualization overlay style"
    )
    parser.add_argument(
        "--show-timeline",
        action="store_true",
        help="Show state timeline in visualization"
    )

    # Other settings
    parser.add_argument(
        "--person-id",
        type=int,
        default=0,
        help="Person ID to track (if multiple people detected)"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output"
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress progress output"
    )

    return parser.parse_args()


def find_video_files(input_dir: str) -> List[Path]:
    """Find all video files in a directory."""
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}
    input_path = Path(input_dir)

    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    video_files = []
    for ext in video_extensions:
        video_files.extend(input_path.glob(f"**/*{ext}"))
        video_files.extend(input_path.glob(f"**/*{ext.upper()}"))

    return sorted(video_files)


def process_single_video(args,
                        video_path: str,
                        output_path: Optional[str] = None,
                        json_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Process a single video file.

    Args:
        args: Parsed command line arguments
        video_path: Path to input video
        output_path: Path for output video
        json_path: Path for JSON results

    Returns:
        Dictionary with processing results
    """
    from src.skeleton_extractor import SkeletonExtractor
    from src.action_recognizer import ActionRecognizer, SlidingWindowRecognizer, MultiStreamRecognizer
    from src.state_machine import BurpeeStateMachine, map_prediction_to_state
    from src.video_visualizer import (
        VideoVisualizer, VisualizationConfig, OverlayStyle,
        create_annotated_video
    )

    video_path = Path(video_path)

    # Set default output paths
    if output_path is None:
        output_path = Path(args.output_dir) / f"{video_path.stem}_annotated{video_path.suffix}"
    else:
        output_path = Path(output_path)

    if json_path is None:
        json_path = Path(args.output_dir) / f"{video_path.stem}_results.json"
    else:
        json_path = Path(json_path)

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.quiet:
        print(f"\n{'='*60}")
        print(f"Processing: {video_path.name}")
        print(f"{'='*60}")

    # Initialize components
    start_time = time.time()

    if not args.quiet:
        print("Initializing models...")

    # 1. Skeleton Extractor
    skeleton_extractor = SkeletonExtractor(
        device=args.device,
        backend=args.backend
    )

    # 2. Action Recognizer
    if args.model_type == "2s-agcn":
        # Use multi-stream recognizer for 2S-AGCN
        if args.verbose:
            print("Using 2S-AGCN with Joint + Bone fusion")

        # For now, use single stream with joint data
        # TODO: Implement proper dual-stream loading
        action_recognizer = ActionRecognizer(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=args.device
        )
    else:
        action_recognizer = ActionRecognizer(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=args.device
        )

    # Wrap in sliding window recognizer
    recognizer = SlidingWindowRecognizer(
        window_size=args.window_size,
        stride=args.stride,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )

    # 3. State Machine
    state_machine = BurpeeStateMachine()

    # 4. Visualizer
    overlay_style_map = {
        "minimal": OverlayStyle.MINIMAL,
        "standard": OverlayStyle.STANDARD,
        "detailed": OverlayStyle.DETAILED,
        "professional": OverlayStyle.PROFESSIONAL,
    }
    viz_config = VisualizationConfig(
        overlay_style=overlay_style_map[args.overlay_style],
        show_timeline=args.show_timeline
    )
    visualizer = VideoVisualizer(config=viz_config)

    if not args.quiet:
        print(f"Models initialized in {time.time() - start_time:.2f}s")

    # Extract skeleton keypoints
    if not args.quiet:
        print("Extracting skeleton keypoints...")

    keypoints_start = time.time()
    keypoints = skeleton_extractor.extract_from_video(
        str(video_path),
        fps=args.fps,
        max_frames=args.max_frames,
        person_id=args.person_id
    )
    keypoints_time = time.time() - keypoints_start

    T, V, C = keypoints.shape

    if not args.quiet:
        print(f"Extracted {T} frames with {V} keypoints in {keypoints_time:.2f}s")

    # Run action recognition
    if not args.quiet:
        print("Running action recognition...")

    recognition_start = time.time()
    predictions, window_details = recognizer.predict_sequence(
        keypoints,
        return_per_window=True
    )
    recognition_time = time.time() - recognition_start

    if not args.quiet:
        print(f"Action recognition completed in {recognition_time:.2f}s")

    # Run state machine validation
    if not args.quiet:
        print("Validating with state machine...")

    states = []
    confidences = []
    state_transitions = []

    for i, (pred, conf) in enumerate(zip(predictions, [d["scores"].max() for d in window_details])):
        mapped_state = map_prediction_to_state(pred, conf)
        actual_state = state_machine.update(mapped_state, float(conf))

        states.append(actual_state.value)
        confidences.append(float(conf))

        # Record transitions
        if actual_state != state_machine.previous_state:
            state_transitions.append({
                "frame": i,
                "from": state_machine.previous_state.value,
                "to": actual_state.value,
                "confidence": float(conf),
            })

    # Compile results
    total_time = time.time() - start_time

    result = {
        "video_path": str(video_path),
        "output_path": str(output_path),
        "json_path": str(json_path),
        "completed_reps": state_machine.completed_reps,
        "incomplete_reps": state_machine.incomplete_reps,
        "quality_score": state_machine.get_quality_score(),
        "smoothness": float(np.mean(state_machine._smoothness_scores)) if state_machine._smoothness_scores else 0.0,
        "consistency": float(np.mean(state_machine._consistency_scores)) if state_machine._consistency_scores else 0.0,
        "state_transitions": state_transitions,
        "states": states,
        "confidences": confidences,
        "frame_count": T,
        "fps": args.fps,
        "processing_time": total_time,
        "keypoints_extraction_time": keypoints_time,
        "recognition_time": recognition_time,
    }

    # Print summary
    if not args.quiet:
        print(f"\n{'='*60}")
        print("RESULTS SUMMARY")
        print(f"{'='*60}")
        print(f"Completed Reps: {result['completed_reps']}")
        print(f"Quality Score: {result['quality_score']:.2f}")
        print(f"Smoothness: {result['smoothness']:.2f}")
        print(f"Consistency: {result['consistency']:.2f}")
        print(f"State Transitions: {len(state_transitions)}")
        print(f"Processing Time: {total_time:.2f}s")
        print(f"  - Keypoints: {keypoints_time:.2f}s")
        print(f"  - Recognition: {recognition_time:.2f}s")
        print(f"Frames Processed: {T}")
        print(f"{'='*60}\n")

    # Save JSON results
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2)

    if not args.quiet:
        print(f"Results saved to: {json_path}")

    # Generate visualization
    if args.visualize:
        if not args.quiet:
            print("Generating annotated video...")

        viz_start = time.time()

        # Get confidences from window details
        window_confidences = [float(d["scores"].max()) for d in window_details]

        # Expand window predictions to frame-level
        frame_states = []
        frame_confidences = []

        for i in range(T):
            # Find which window this frame belongs to
            window_idx = min(i // args.stride, len(predictions) - 1)
            frame_states.append(states[window_idx] if window_idx < len(states) else "unknown")
            frame_confidences.append(window_confidences[window_idx] if window_idx < len(window_confidences) else 1.0)

        success = create_annotated_video(
            str(video_path),
            keypoints,
            frame_states,
            frame_confidences,
            str(output_path),
            config=viz_config,
            fps=30.0  # Default output FPS
        )

        viz_time = time.time() - viz_start

        if success:
            if not args.quiet:
                print(f"Annotated video saved to: {output_path}")
                print(f"Visualization time: {viz_time:.2f}s")
        else:
            print(f"Warning: Failed to create annotated video")

    return result


def process_batch(args) -> List[Dict[str, Any]]:
    """Process multiple videos from a directory."""
    video_files = find_video_files(args.input_dir)

    if not video_files:
        print(f"No video files found in: {args.input_dir}")
        return []

    print(f"Found {len(video_files)} video files")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    successful = 0
    failed = 0

    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{len(video_files)}] Processing: {video_path.name}")

        try:
            result = process_single_video(
                args,
                str(video_path),
                output_path=str(output_dir / f"{video_path.stem}_annotated{video_path.suffix}"),
                json_path=str(output_dir / f"{video_path.stem}_results.json")
            )
            results.append(result)
            successful += 1
        except Exception as e:
            print(f"Error processing {video_path.name}: {e}")
            failed += 1
            if args.verbose:
                import traceback
                traceback.print_exc()

    # Print batch summary
    print(f"\n{'='*60}")
    print("BATCH PROCESSING SUMMARY")
    print(f"{'='*60}")
    print(f"Total: {len(video_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}\n")

    return results


def main():
    """Main entry point."""
    args = parse_args()

    # Validate arguments
    if not args.input and not args.input_dir:
        print("Error: Either --input or --input-dir must be specified")
        sys.exit(1)

    if args.input and args.input_dir:
        print("Warning: Both --input and --input-dir specified. Using --input.")

    # Process video(s)
    if args.input:
        result = process_single_video(args, args.input, args.output, args.json_output)

        # Exit with appropriate code
        if result["completed_reps"] == 0:
            sys.exit(1)  # No reps detected
        else:
            sys.exit(0)  # Success
    else:
        results = process_batch(args)

        if len(results) == 0:
            sys.exit(1)
        else:
            sys.exit(0)


if __name__ == "__main__":
    main()
