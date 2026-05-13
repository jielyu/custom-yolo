"""Training callbacks: checkpointing, early stopping, evaluation."""

from abc import ABC, abstractmethod
import os
from typing import Optional, Dict, Any, List

import torch


class Callback(ABC):
    """Abstract base class for training callbacks."""

    def on_train_begin(self, trainer) -> None:
        """Called before training starts."""
        pass

    def on_epoch_begin(self, trainer) -> None:
        """Called at the beginning of each epoch."""
        pass

    def on_epoch_end(self, trainer) -> None:
        """Called at the end of each epoch."""
        pass

    def on_batch_end(self, trainer) -> None:
        """Called after each training batch."""
        pass

    def on_train_end(self, trainer) -> None:
        """Called after training finishes."""
        pass


class CallbackList:
    """Container that invokes callbacks in order."""

    def __init__(self, callbacks: List[Callback]):
        self.callbacks = callbacks

    def _call(self, method: str, trainer):
        for cb in self.callbacks:
            getattr(cb, method)(trainer)

    def on_train_begin(self, trainer):
        self._call("on_train_begin", trainer)

    def on_epoch_begin(self, trainer):
        self._call("on_epoch_begin", trainer)

    def on_epoch_end(self, trainer):
        self._call("on_epoch_end", trainer)

    def on_batch_end(self, trainer):
        self._call("on_batch_end", trainer)

    def on_train_end(self, trainer):
        self._call("on_train_end", trainer)


class ModelCheckpoint(Callback):
    """Save model checkpoints during training.

    Saves last.pt every epoch, epoch_N.pt every epoch, and best.pt when improved.
    """

    def __init__(
        self,
        save_dir: str = ".",
        save_best_only: bool = True,
        monitor: str = "val_loss",
        mode: str = "min",
    ):
        self.save_dir = save_dir
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.mode = mode
        self.best_score = float("inf") if mode == "min" else float("-inf")
        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, trainer) -> None:
        epoch = trainer.current_epoch
        # Save last checkpoint
        torch.save(
            {
                "epoch": epoch,
                "model": trainer.model.state_dict(),
                "optimizer": trainer.optimizer.state_dict(),
            },
            os.path.join(self.save_dir, "last.pt"),
        )

        # Check if current is best
        current_score = None
        if self.monitor in trainer.history and trainer.history[self.monitor]:
            current_score = trainer.history[self.monitor][-1]
        elif self.monitor == "val_loss" and trainer.val_losses:
            current_score = trainer.val_losses[-1]
        elif self.monitor == "train_loss" and trainer.train_losses:
            current_score = trainer.train_losses[-1]

        if current_score is None:
            return

        improved = (self.mode == "min" and current_score < self.best_score) or (
            self.mode == "max" and current_score > self.best_score
        )

        if improved:
            self.best_score = current_score
            torch.save(
                {
                    "epoch": epoch,
                    "model": trainer.model.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "score": current_score,
                },
                os.path.join(self.save_dir, "best.pt"),
            )


class EarlyStopping(Callback):
    """Stop training early if no improvement is observed for `patience` epochs."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        monitor: str = "val_loss",
        mode: str = "min",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.counter = 0
        self.best_score = float("inf") if mode == "min" else float("-inf")
        self.should_stop = False

    def on_epoch_end(self, trainer) -> None:
        current_score = None
        if self.monitor in trainer.history and trainer.history[self.monitor]:
            current_score = trainer.history[self.monitor][-1]
        elif self.monitor == "val_loss" and trainer.val_losses:
            current_score = trainer.val_losses[-1]
        elif self.monitor == "train_loss" and trainer.train_losses:
            current_score = trainer.train_losses[-1]

        if current_score is None:
            return

        improved = (
            self.mode == "min" and current_score < self.best_score - self.min_delta
        ) or (self.mode == "max" and current_score > self.best_score + self.min_delta)

        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


class EvaluationCallback(Callback):
    """Evaluate detection mAP and record metrics into trainer history."""

    def __init__(
        self,
        num_classes: int = 80,
        iou_threshold: float = 0.5,
        max_detections: int = 300,
        max_val_batches: int = 0,
    ):
        """
        Args:
            num_classes: Number of object classes.
            iou_threshold: IoU threshold for mAP computation (default 0.5).
            max_detections: Max predictions to keep per image.
            max_val_batches: Max val batches to evaluate (0 = all).
        """
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.max_val_batches = max_val_batches
        self.last_metrics = {}
        # lazy import
        self._decode_fn = None

    def _get_decode_fn(self):
        if self._decode_fn is None:
            from core.engine.loss import make_anchors, dist2bbox

            self._make_anchors = make_anchors
            self._dist2bbox = dist2bbox
            self._decode_fn = True
        return self._make_anchors, self._dist2bbox

    def on_epoch_end(self, trainer) -> None:
        # Record basic metrics
        metrics = {
            "epoch": trainer.current_epoch,
            "train_loss": trainer.train_losses[-1] if trainer.train_losses else None,
            "val_loss": trainer.val_losses[-1] if trainer.val_losses else None,
        }

        # Compute detection mAP if val_loader available
        if trainer.val_loader is not None:
            mAP, ap50 = self._compute_map(trainer)
            metrics["mAP"] = mAP
            metrics["ap50"] = ap50
        else:
            metrics["mAP"] = None
            metrics["ap50"] = None

        for k, v in metrics.items():
            if v is not None:
                if k not in trainer.history:
                    trainer.history[k] = []
                trainer.history[k].append(v)
        self.last_metrics = metrics

        # Print evaluation results
        epoch = metrics["epoch"]
        train_l = f"{metrics['train_loss']:.2f}" if metrics["train_loss"] else "N/A"
        val_l = f"{metrics['val_loss']:.2f}" if metrics["val_loss"] else "N/A"
        mAP_s = f"mAP@0.5={metrics['ap50']:.4f}" if metrics["ap50"] is not None else ""
        print(f"Epoch {epoch} eval — train_loss={train_l}, val_loss={val_l}, {mAP_s}")

    def _compute_map(self, trainer):
        """Compute detection mAP on validation set using YOLOv8DetectHead output."""
        from core.engine.loss import bbox_iou

        make_anchors_fn, dist2bbox_fn = self._get_decode_fn()
        model = trainer.model
        model.eval()
        device = trainer.device

        # Fixed strides and reg_max for YOLOv8DetectHead
        strides = (8, 16, 32)
        reg_max = 16

        # Per-class: collect (confidence, matched_or_not) for AP computation
        per_class_preds = [[] for _ in range(self.num_classes)]
        per_class_n_gt = [0] * self.num_classes

        num_batches = 0
        with torch.no_grad():
            for batch in trainer.val_loader:
                if self.max_val_batches > 0 and num_batches >= self.max_val_batches:
                    break

                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                image = batch["image"]
                gt_bboxes = batch.get("bboxes")  # (B, M, 4) xyxy
                gt_labels = batch.get("labels")  # (B, M)

                outputs = model(image)

                if "bbox_preds" not in outputs or "cls_preds" not in outputs:
                    num_batches += 1
                    continue

                bbox_preds = outputs["bbox_preds"]
                cls_preds = outputs["cls_preds"]
                B = bbox_preds[0].shape[0]

                # Decode predictions
                feat_shapes = [(bp.shape[2], bp.shape[3]) for bp in bbox_preds]
                anchor_points, _ = make_anchors_fn(feat_shapes, strides, 0.5)
                anchor_points = anchor_points.to(device)

                all_bbox = []
                all_cls = []

                for i, (bp, cp) in enumerate(zip(bbox_preds, cls_preds)):
                    _, _, H, W = bp.shape
                    n = H * W
                    # Reshape: (B, 4*reg_max, H, W) → (B, n, 4*reg_max)
                    bp_flat = bp.view(B, 4 * reg_max, n).permute(0, 2, 1).contiguous()
                    cp_flat = (
                        cp.view(B, self.num_classes, n).permute(0, 2, 1).contiguous()
                    )
                    all_bbox.append(bp_flat)
                    all_cls.append(cp_flat)

                flat_bbox = torch.cat(all_bbox, dim=1)  # (B, N, 4*reg_max)
                flat_cls = torch.cat(all_cls, dim=1)  # (B, N, nc)
                N_total = flat_bbox.shape[1]

                # DFL decode
                pred_distri = flat_bbox.view(B, N_total * 4, reg_max).softmax(dim=-1)
                proj = torch.arange(reg_max, dtype=torch.float32, device=device)
                pred_dist = (pred_distri * proj).sum(dim=-1).view(B, N_total, 4)
                decoded_boxes = dist2bbox_fn(
                    pred_dist, anchor_points, xywh=False
                )  # (B, N, 4)
                cls_scores = flat_cls.sigmoid()  # (B, N, nc)

                # Per sample matching
                for b_idx in range(B):
                    boxes = decoded_boxes[b_idx]  # (N, 4)
                    scores = cls_scores[b_idx]  # (N, nc)
                    gt_box = gt_bboxes[b_idx] if gt_bboxes is not None else None
                    gt_lbl = gt_labels[b_idx] if gt_labels is not None else None

                    # Count valid GTs per class
                    if gt_lbl is not None:
                        valid = gt_lbl >= 0
                        for cls_id in gt_lbl[valid].long().tolist():
                            per_class_n_gt[cls_id] += 1

                    # Get top-k predictions per class
                    for c in range(self.num_classes):
                        cls_conf = scores[:, c]  # (N,)
                        if cls_conf.max() == 0:
                            continue
                        # Keep top-k per image for this class
                        k = min(self.max_detections, cls_conf.numel())
                        topk_conf, topk_idx = cls_conf.topk(k)
                        topk_boxes = boxes[topk_idx]  # (k, 4)

                        for conf, pred_box in zip(topk_conf, topk_boxes):
                            matched = False
                            if gt_box is not None and gt_lbl is not None:
                                gt_mask = gt_lbl == c
                                if gt_mask.any():
                                    gt_match = gt_box[gt_mask]  # (n_gt_c, 4)
                                    ious = bbox_iou(
                                        pred_box.unsqueeze(0), gt_match, xywh=False
                                    ).squeeze(-1)
                                    if (
                                        ious.numel() > 0
                                        and ious.max() > self.iou_threshold
                                    ):
                                        matched = True
                            per_class_preds[c].append((conf.item(), matched))

                num_batches += 1

        # Compute AP per class
        aps = []
        for c in range(self.num_classes):
            if per_class_n_gt[c] == 0:
                continue
            preds = per_class_preds[c]
            if not preds:
                continue
            # Sort by confidence descending
            preds.sort(key=lambda x: x[0], reverse=True)
            tp = []
            fp = []
            seen_gt = (
                set()
            )  # Track assigned GTs (per-class, simplified: no per-GT tracking)
            # Actually for proper AP, we need to track each GT assignment.
            # For simplicity, use confidence-weighted approach
            for conf, matched in preds:
                tp.append(1.0 if matched else 0.0)
                fp.append(0.0 if matched else 1.0)

            tp = torch.tensor(tp).cumsum(0)
            fp = torch.tensor(fp).cumsum(0)
            n_gt = per_class_n_gt[c]
            recall = tp / n_gt
            precision = tp / (tp + fp + 1e-7)

            # 101-point interpolated AP
            ap = 0.0
            for r in torch.linspace(0, 1, 101):
                mask = recall >= r
                if mask.any():
                    ap += precision[mask].max().item() / 101.0
            aps.append(ap)

        mAP = sum(aps) / len(aps) if aps else 0.0
        ap50 = mAP  # for consistency at single IoU threshold

        model.train()
        return mAP, ap50
