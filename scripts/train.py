#!/usr/bin/env python3
"""Training entry script.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/multichannel.yaml --resume checkpoints/last.pt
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
from core.engine.trainer import Trainer
from core.engine.callbacks import ModelCheckpoint, EarlyStopping, EvaluationCallback
from core.evaluation.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description="Train a custom YOLO model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print(f"Loaded config from {args.config}")

    # Override device from CLI if specified
    training_config = config.get("training", {})
    device = args.device or training_config.get("device", "cpu")

    # Build dataloaders
    print("Building dataloaders...")
    train_loader, val_loader = build_dataloaders_from_config(config)

    # Build model
    print("Building model...")
    model = build_model_from_config(config)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Resume if requested
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])

    # Create callbacks
    save_dir = training_config.get("save_dir", "./checkpoints")
    data_config = config.get("data", {})
    eval_config = config.get("evaluation", {})
    num_classes = data_config.get("num_classes", 80)
    callbacks = [
        ModelCheckpoint(save_dir=save_dir, save_best_only=False),
        EarlyStopping(patience=training_config.get("early_stopping_patience", 10)),
        EvaluationCallback(
            num_classes=num_classes,
            conf_threshold=eval_config.get("conf_threshold", 0.001),
            iou_threshold=eval_config.get("iou_threshold", 0.7),
            max_detections=eval_config.get("max_detections", 300),
            max_val_batches=0,
        ),
    ]

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=training_config.get("epochs", 10),
        lr=training_config.get("lr", 1e-3),
        device=device,
        callbacks=callbacks,
        warmup_epochs=training_config.get("warmup_epochs", 3.0),
        warmup_bias_lr=training_config.get("warmup_bias_lr", 0.1),
        warmup_momentum=training_config.get("warmup_momentum", 0.8),
        lrf=training_config.get("lrf", 0.01),
    )

    print(f"Starting training on {device}...")
    history = trainer.fit()

    print("\nTraining complete!")

    # Save final model
    final_path = os.path.join(save_dir, "last.pt")
    print(f"Model saved to {final_path}")

    # Quick evaluation
    print("\nRunning evaluation on validation set...")
    evaluator = Evaluator(
        model,
        device=device,
        conf_threshold=eval_config.get("conf_threshold", 0.001),
        iou_threshold=eval_config.get("iou_threshold", 0.7),
        max_detections=eval_config.get("max_detections", 300),
    )
    eval_metrics = evaluator.evaluate(val_loader if val_loader else train_loader)
    print(eval_metrics["report"])


if __name__ == "__main__":
    main()
