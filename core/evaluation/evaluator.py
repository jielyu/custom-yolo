"""Independent evaluator for model performance assessment."""

import time
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import numpy as np

try:
    from thop import profile, clever_format
    HAS_THOP = True
except ImportError:
    HAS_THOP = False


class Evaluator:
    """Independent evaluator for model metrics.

    Can be used standalone or called from training callbacks.
    Computes accuracy, mAP, FPS, inference time, parameter count, and FLOPs.
    """

    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def evaluate(self, data_loader, num_classes: int = 10) -> Dict[str, Any]:
        """Run full evaluation on a data loader.

        Returns:
            Dict with keys: accuracy, map, fps, inference_time_ms,
            num_params, flops, report.
        """
        self.model.eval()

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in data_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                image = batch["image"]
                labels = batch.get("labels")

                outputs = self.model(image)

                # Handle both head formats:
                # - YOLOv8DetectHead: {'bbox_preds': [...], 'cls_preds': [...]}
                # - DetectionHead: {'predictions': [(B, na, 5+nc, H, W), ...]}
                if 'cls_preds' in outputs:
                    # Anchor-free head: use cls_preds from largest scale (highest res)
                    cls_scores = outputs['cls_preds'][0]  # (B, nc, H, W)
                    batch_preds = cls_scores.mean(dim=[2, 3]).argmax(dim=1)  # (B,)
                elif 'predictions' in outputs:
                    predictions = outputs['predictions']
                    if isinstance(predictions, list):
                        pred = predictions[0]  # (B, na, 5+num_classes, H, W)
                        class_scores = pred[:, 0, 4:, :, :]  # (B, num_classes, H, W)
                        batch_preds = class_scores.mean(dim=[2, 3]).argmax(dim=1)
                    else:
                        batch_preds = predictions.argmax(dim=1)
                else:
                    # Fallback: treat outputs directly
                    batch_preds = outputs.argmax(dim=1)

                all_preds.append(batch_preds.cpu())
                if labels is not None:
                    # Use first valid label for each sample
                    sample_labels = labels[:, 0] if labels.dim() > 1 else labels
                    all_targets.append(sample_labels.cpu())

        preds = torch.cat(all_preds) if all_preds else torch.tensor([])
        targets = torch.cat(all_targets) if all_targets else torch.tensor([])

        metrics = {}

        # Accuracy
        if len(preds) > 0 and len(targets) > 0:
            correct = (preds == targets).sum().item()
            metrics["accuracy"] = correct / len(targets)
            metrics["map"] = self._compute_simple_map(preds, targets, num_classes)
        else:
            metrics["accuracy"] = 0.0
            metrics["map"] = 0.0

        # Model complexity
        metrics["num_params"] = self.count_params()
        metrics["flops"] = self.count_flops()
        metrics["trainable_params"] = self.count_params(only_trainable=True)

        # Speed
        speed_metrics = self.evaluate_speed(data_loader)
        metrics.update(speed_metrics)

        # Report
        metrics["report"] = self.generate_report(metrics)

        return metrics

    def _compute_simple_map(self, preds, targets, num_classes: int) -> float:
        """Simplified mAP computation (per-class average precision)."""
        aps = []
        for c in range(num_classes):
            pred_c = (preds == c)
            target_c = (targets == c)
            tp = (pred_c & target_c).sum().item()
            fp = (pred_c & ~target_c).sum().item()
            fn = (~pred_c & target_c).sum().item()
            if tp + fp > 0:
                precision = tp / (tp + fp)
            else:
                precision = 0.0
            if tp + fn > 0:
                recall = tp / (tp + fn)
            else:
                recall = 0.0
            # AP approximated by precision * recall
            aps.append(precision * recall)
        return np.mean(aps) if aps else 0.0

    def count_params(self, only_trainable: bool = False) -> int:
        """Count model parameters.

        Args:
            only_trainable: If True, only count trainable parameters.

        Returns:
            Number of parameters.
        """
        if only_trainable:
            return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.model.parameters())

    def count_flops(self, input_size=(3, 640, 640)) -> Optional[float]:
        """Count FLOPs using thop library.

        Args:
            input_size: (C, H, W) input shape.

        Returns:
            FLOPs count or None if thop is unavailable.
        """
        if not HAS_THOP:
            return None
        try:
            dummy = torch.randn(1, *input_size).to(self.device)
            flops, _ = profile(self.model, inputs=(dummy,), verbose=False)
            return flops
        except Exception:
            return None

    def evaluate_speed(self, data_loader, warmup: int = 5, num_iters: int = 50) -> Dict[str, float]:
        """Measure inference speed (FPS, inference time).

        Args:
            data_loader: DataLoader to sample inputs from.
            warmup: Number of warmup iterations.
            num_iters: Number of timing iterations.

        Returns:
            Dict with 'fps' and 'inference_time_ms'.
        """
        self.model.eval()

        # Get a sample batch
        sample_batch = next(iter(data_loader))
        sample_input = sample_batch["image"]
        if isinstance(sample_input, torch.Tensor):
            sample_input = sample_input[0:1].to(self.device)  # Single sample

        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(sample_input)

        # Timing
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        start = time.time()
        with torch.no_grad():
            for _ in range(num_iters):
                _ = self.model(sample_input)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.time() - start
        fps = num_iters / elapsed
        inference_time_ms = (elapsed / num_iters) * 1000

        return {"fps": fps, "inference_time_ms": inference_time_ms}

    def generate_report(self, metrics: Dict[str, Any]) -> str:
        """Generate a human-readable evaluation report.

        Args:
            metrics: Metrics dict from evaluate().

        Returns:
            Multi-line string report.
        """
        lines = [
            "=" * 50,
            "           MODEL EVALUATION REPORT",
            "=" * 50,
            "",
            f"  Accuracy:        {metrics.get('accuracy', 0):.4f}",
            f"  mAP:             {metrics.get('map', 0):.4f}",
            f"  FPS:             {metrics.get('fps', 0):.2f}",
            f"  Inference Time:  {metrics.get('inference_time_ms', 0):.2f} ms",
            f"  Total Params:    {metrics.get('num_params', 0):,}",
            f"  Trainable Params:{metrics.get('trainable_params', 0):,}",
        ]

        flops = metrics.get('flops')
        if flops is not None:
            lines.append(f"  FLOPs:           {flops:,.0f}")

        lines.extend([
            "",
            "=" * 50,
        ])

        return "\n".join(lines)
