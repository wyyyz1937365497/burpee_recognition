"""
Model Download Script (Fixed Version)

This script downloads pre-trained models for MMDetection, MMPose, and MMAction2.
Updated for OpenMMLab 1.x versions.

Fixed issues:
- Updated all download URLs to current valid links
- Added MMAction2 1.x model links
- Added proper error handling
"""

import os
import sys
from pathlib import Path
import urllib.request
from typing import Dict, List, Optional
import hashlib
import json


# Model URLs - Updated for OpenMMLab 1.x
MODELS = {
    "mmdetection": {
"faster_rcnn_r50_fpn": {
    "config": "https://raw.githubusercontent.com/open-mmlab/mmdetection/main/configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py",
    "checkpoint": (
        "https://download.openxlab.org.cn/models/mmdetection/FasterR-CNN/weight/"
        "faster-rcnn_r50_fpn_1x_coco"
    ),
},
        "rtmdet_tiny": {
            "config": "https://raw.githubusercontent.com/open-mmlab/mmdetection/main/configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py",
            "checkpoint": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth",
        },
    },
    "mmpose": {
"rtmpose_m": {
    "config": "https://raw.githubusercontent.com/open-mmlab/mmpose/main/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py",
    "checkpoint": (
        "https://download.openxlab.org.cn/models/mmpose/RTMPose/weight/"
        "rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192"
    ),
},
        "hrnet_w48": {
            "config": "https://raw.githubusercontent.com/open-mmlab/mmpose/main/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w48_8xb32-210e_coco-256x192.py",
            "checkpoint": "https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_256x192-b9e0b3ab_20200708.pth",
        },
    },
    "mmaction2": {
        # AGCN models for skeleton-based action recognition
        "2s-agcn_joint_ntu60": {
            "config": "https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/skeleton/2s-agcn/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d.py",
            "checkpoint": "https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221222-4c0ed77e.pth",
            "description": "2S-AGCN Joint stream model trained on NTU60-XSub (88.60% Top-1)",
        },
        "2s-agcn_bone_ntu60": {
            "config": "https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/skeleton/2s-agcn/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d.py",
            "checkpoint": "https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-bone-u100-80e_ntu60-xsub-keypoint-2d_20221222-293878b5.pth",
            "description": "2S-AGCN Bone stream model trained on NTU60-XSub (91.59% Top-1)",
        },
        "2s-agcn_joint-motion_ntu60": {
            "config": "https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/skeleton/2s-agcn/2s-agcn_8xb16-joint-motion-u100-80e_ntu60-xsub-keypoint-2d.py",
            "checkpoint": "https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-joint-motion-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-joint-motion-u100-80e_ntu60-xsub-keypoint-2d_20221222-0c86e3a1.pth",
            "description": "2S-AGCN Joint-Motion stream model (88.02% Top-1)",
        },
        "2s-agcn_bone-motion_ntu60": {
            "config": "https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/skeleton/2s-agcn/2s-agcn_8xb16-bone-motion-u100-80e_ntu60-xsub-keypoint-2d.py",
            "checkpoint": "https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/2s-agcn_8xb16-bone-motion-u100-80e_ntu60-xsub-keypoint-2d/2s-agcn_8xb16-bone-motion-u100-80e_ntu60-xsub-keypoint-2d_20221222-87996f0d.pth",
            "description": "2S-AGCN Bone-Motion stream model (88.82% Top-1)",
        },
        # ST-GCN models
"stgcn_ntu60": {
    "config": "https://raw.githubusercontent.com/open-mmlab/mmaction2/main/configs/skeleton/stgcn/stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d.py",
    "checkpoint": (
        "https://download.openxlab.org.cn/models/mmaction2/ST-GCN/weight/"
        "stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d"
    ),
    "description": "ST-GCN model trained on NTU60-XSub (88.95% Top-1, joint stream, NTU60_XSub_2D)",
},
    },
}

# Recommended model combinations for burpee recognition
RECOMMENDED_MODELS = {
    "minimal": [
        ("mmdetection", "faster_rcnn_r50_fpn"),
        ("mmpose", "rtmpose_m"),
        ("mmaction2", "2s-agcn_joint_ntu60"),
    ],
    "full": [
        ("mmdetection", "faster_rcnn_r50_fpn"),
        ("mmpose", "rtmpose_m"),
        ("mmaction2", "2s-agcn_joint_ntu60"),
        ("mmaction2", "2s-agcn_bone_ntu60"),
    ],
    "best_accuracy": [
        ("mmdetection", "rtmdet_tiny"),
        ("mmpose", "rtmpose_m"),
        ("mmaction2", "2s-agcn_joint_ntu60"),
        ("mmaction2", "2s-agcn_bone_ntu60"),
        ("mmaction2", "2s-agcn_joint-motion_ntu60"),
        ("mmaction2", "2s-agcn_bone-motion_ntu60"),
    ],
}


def download_file(url: str, output_path: str, desc: str = "file") -> bool:
    """
    Download a file with progress bar.

    Args:
        url: URL to download from
        output_path: Local path to save to
        desc: Description for progress bar

    Returns:
        True if successful
    """
    try:
        print(f"Downloading {desc}: {url}")

        def report_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded * 100.0 / total_size, 100) if total_size > 0 else 0
            sys.stdout.write(f"\rProgress: {percent:.1f}%")
            sys.stdout.flush()

        # Create directory if needed
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        urllib.request.urlretrieve(url, output_path, reporthook=report_progress)
        print("\nDownload complete!")
        return True

    except Exception as e:
        print(f"\nError downloading {desc}: {e}")
        return False


def download_model(model_type: str,
                  model_name: str,
                  output_dir: str) -> bool:
    """
    Download a specific model.

    Args:
        model_type: Type of model ("mmdetection", "mmpose", "mmaction2")
        model_name: Name of the model
        output_dir: Directory to save models

    Returns:
        True if successful
    """
    if model_type not in MODELS:
        print(f"Unknown model type: {model_type}")
        return False

    if model_name not in MODELS[model_type]:
        print(f"Unknown model: {model_name} for type {model_type}")
        print(f"Available models: {list(MODELS[model_type].keys())}")
        return False

    model_info = MODELS[model_type][model_name]

    # Print description if available
    if "description" in model_info:
        print(f"\nModel: {model_name}")
        print(f"Description: {model_info['description']}")

    # Create output directory
    output_path = Path(output_dir) / model_type
    output_path.mkdir(parents=True, exist_ok=True)

    success = True

    # Download config
    if "config" in model_info:
        config_file = output_path / f"{model_name}.py"
        if not config_file.exists():
            print(f"\n{'='*60}")
            print(f"Downloading config: {model_type}/{model_name}")
            print(f"{'='*60}")
            if not download_file(model_info["config"], str(config_file), "config"):
                success = False
        else:
            print(f"Config already exists: {config_file}")

    # Download checkpoint
    if "checkpoint" in model_info:
        checkpoint_file = output_path / f"{model_name}.pth"
        if not checkpoint_file.exists():
            print(f"\n{'='*60}")
            print(f"Downloading checkpoint: {model_type}/{model_name}")
            print(f"{'='*60}")
            if not download_file(model_info["checkpoint"], str(checkpoint_file), "checkpoint"):
                success = False
        else:
            print(f"Checkpoint already exists: {checkpoint_file}")

    return success


def download_all_models(output_dir: str = "checkpoints") -> Dict[str, bool]:
    """
    Download all available models.

    Args:
        output_dir: Directory to save models

    Returns:
        Dictionary of download results
    """
    results = {}

    print("Starting model downloads...")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")

    for model_type, models in MODELS.items():
        print(f"\nProcessing {model_type} models...")
        results[model_type] = {}

        for model_name in models:
            success = download_model(model_type, model_name, output_dir)
            results[model_type][model_name] = success

    return results


def download_recommended(preset: str = "minimal", output_dir: str = "checkpoints") -> Dict[str, bool]:
    """
    Download recommended models for burpee recognition.

    Args:
        preset: Preset name ("minimal", "full", "best_accuracy")
        output_dir: Directory to save models

    Returns:
        Dictionary of download results
    """
    if preset not in RECOMMENDED_MODELS:
        print(f"Unknown preset: {preset}")
        print(f"Available presets: {list(RECOMMENDED_MODELS.keys())}")
        return {}

    print(f"Downloading recommended models (preset: {preset})...")
    results = {}

    for model_type, model_name in RECOMMENDED_MODELS[preset]:
        success = download_model(model_type, model_name, output_dir)
        results[f"{model_type}/{model_name}"] = success

    return results


def verify_downloads(output_dir: str = "checkpoints") -> Dict[str, bool]:
    """
    Verify that all models were downloaded successfully.

    Args:
        output_dir: Directory containing models

    Returns:
        Dictionary of verification results
    """
    results = {}
    output_path = Path(output_dir)

    for model_type, models in MODELS.items():
        results[model_type] = {}

        for model_name in models:
            model_dir = output_path / model_type
            config_file = model_dir / f"{model_name}.py"
            checkpoint_file = model_dir / f"{model_name}.pth"

            config_ok = config_file.exists()
            checkpoint_ok = checkpoint_file.exists()

            results[model_type][model_name] = config_ok and checkpoint_ok

            if config_ok and checkpoint_ok:
                print(f"✓ {model_type}/{model_name}")
            else:
                print(f"✗ {model_type}/{model_name}")
                if not config_ok:
                    print(f"  Missing: {config_file}")
                if not checkpoint_ok:
                    print(f"  Missing: {checkpoint_file}")

    return results


def print_model_info():
    """Print information about available models."""
    print("\n" + "="*60)
    print("Available Models")
    print("="*60)
    
    for model_type, models in MODELS.items():
        print(f"\n{model_type.upper()}:")
        for model_name, info in models.items():
            print(f"  - {model_name}")
            if "description" in info:
                print(f"    {info['description']}")
    
    print("\n" + "="*60)
    print("Recommended Presets")
    print("="*60)
    for preset, models in RECOMMENDED_MODELS.items():
        print(f"\n{preset}:")
        for model_type, model_name in models:
            print(f"  - {model_type}/{model_name}")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Download models for burpee recognition")
    parser.add_argument("--output-dir", default="checkpoints", help="Output directory")
    parser.add_argument("--type", choices=["mmdetection", "mmpose", "mmaction2", "all"],
                       default="all", help="Model type to download")
    parser.add_argument("--model", help="Specific model name (requires --type)")
    parser.add_argument("--preset", choices=["minimal", "full", "best_accuracy"],
                       help="Download recommended preset")
    parser.add_argument("--verify", action="store_true", help="Only verify downloads")
    parser.add_argument("--info", action="store_true", help="Print model information")
    parser.add_argument("--list", action="store_true", help="List available models")

    args = parser.parse_args()

    if args.info or args.list:
        print_model_info()
        return

    if args.verify:
        print("Verifying downloaded models...")
        verify_downloads(args.output_dir)
        return

    if args.preset:
        download_recommended(args.preset, args.output_dir)
    elif args.model and args.type:
        download_model(args.type, args.model, args.output_dir)
    elif args.type == "all":
        download_all_models(args.output_dir)
    else:
        # Download all models of specified type
        for model_name in MODELS[args.type]:
            download_model(args.type, model_name, args.output_dir)

    # Verify downloads
    print("\n" + "="*60)
    print("Verifying downloads...")
    print("="*60)
    verify_downloads(args.output_dir)


if __name__ == "__main__":
    main()
