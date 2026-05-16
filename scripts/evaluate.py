#!/usr/bin/env python3
"""Independent evaluation entry script.

Usage:
    python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pt
    python scripts/evaluate.py --config configs/multichannel.yaml --checkpoint checkpoints/best.pt --device cuda
"""

import argparse
import os
import sys
import yaml

import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.data.dataloader import build_dataloaders_from_config
from core.model.builder import build_model_from_config
from core.evaluation.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description="Evaluate a custom YOLO model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cuda/cpu)")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print(f"Loaded config from {args.config}")

    # Build dataloaders (we only need validation)
    print("Building dataloaders...")
    _, val_loader = build_dataloaders_from_config(config)

    # Build model
    print("Building model...")
    model = build_model_from_config(config)

    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        sys.exit(1)

    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    epoch = checkpoint.get("epoch", "unknown")
    print(f"Loaded model from epoch {epoch}")

    # Evaluate
    eval_config = config.get("evaluation", {})
    num_classes = eval_config.get("num_classes", 10)

    data_loader = val_loader
    if data_loader is None:
        # Fallback: create a train loader for evaluation
        _, data_loader = build_dataloaders_from_config(config)
        data_loader = data_loader or _
        print("Warning: No validation loader, using train loader for evaluation")

    evaluator = Evaluator(
        model,
        device=args.device,
        conf_threshold=eval_config.get("conf_threshold", 0.001),
        iou_threshold=eval_config.get("iou_threshold", 0.7),
        max_detections=eval_config.get("max_detections", 300),
    )
    print(f"Evaluating on {args.device}...")
    metrics = evaluator.evaluate(data_loader, num_classes=num_classes)

    # Print report
    print(metrics["report"])

    # Save metrics to file
    report_path = args.checkpoint.replace(".pt", "_report.txt")
    with open(report_path, "w") as f:
        f.write(metrics["report"])
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
