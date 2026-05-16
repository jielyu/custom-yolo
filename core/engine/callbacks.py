"""Training callbacks: checkpointing, early stopping, evaluation."""

from abc import ABC, abstractmethod
import os
from typing import Optional, Dict, Any, List

import torch
import numpy as np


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
        conf_threshold: float = 0.001,
        iou_threshold: float = 0.7,
        max_detections: int = 300,
        max_val_batches: int = 0,
    ):
        """
        Args:
            num_classes: Number of object classes.
            conf_threshold: Confidence threshold for NMS (default 0.001).
            iou_threshold: IoU threshold for NMS (default 0.7).
            max_detections: Max predictions to keep per image.
            max_val_batches: Max val batches to evaluate (0 = all).
        """
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold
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
        if getattr(trainer, "val_loader", None) is not None:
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
        """Compute COCO-style detection mAP using pycocotools.

        Supports both YOLOv8DetectHead (bbox_preds/cls_preds) and
        DetectionHead (predictions) output formats.

        Returns:
            Tuple of (mAP@0.5:0.95, mAP@0.5).
        """
        from core.evaluation.metrics import compute_coco_map

        make_anchors_fn, dist2bbox_fn = self._get_decode_fn()
        model = trainer.model
        model.eval()
        device = trainer.device

        # Collect per-image data
        all_gt_boxes: List[np.ndarray] = []
        all_gt_labels: List[np.ndarray] = []
        all_pred_boxes: List[np.ndarray] = []
        all_pred_scores: List[np.ndarray] = []
        all_pred_labels: List[np.ndarray] = []
        image_hw = (640, 640)  # fallback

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
                gt_bboxes = batch.get("bboxes")
                gt_labels = batch.get("labels")

                B, _, H_img, W_img = image.shape
                image_hw = (H_img, W_img)

                outputs = model(image)

                # --- Collect per-image GT ---
                for b_idx in range(B):
                    if gt_bboxes is not None and gt_labels is not None:
                        gt_box = gt_bboxes[b_idx].cpu().numpy()
                        gt_lbl = gt_labels[b_idx].cpu().numpy()
                        valid = gt_lbl >= 0
                        all_gt_boxes.append(gt_box[valid])
                        all_gt_labels.append(gt_lbl[valid])
                    else:
                        all_gt_boxes.append(
                            np.zeros((0, 4), dtype=np.float32)
                        )
                        all_gt_labels.append(
                            np.zeros((0,), dtype=np.int64)
                        )

                # --- Decode predictions per image ---
                if "bbox_preds" in outputs and "cls_preds" in outputs:
                    decoded = self._decode_v8_predictions(
                        outputs, B, H_img, W_img,
                        make_anchors_fn, dist2bbox_fn, device,
                    )
                elif "predictions" in outputs:
                    decoded = self._decode_v5_predictions(
                        outputs, B, H_img, W_img, device,
                    )
                else:
                    decoded = [
                        (
                            np.zeros((0, 4), dtype=np.float32),
                            np.zeros((0,), dtype=np.float32),
                            np.zeros((0,), dtype=np.int64),
                        )
                        for _ in range(B)
                    ]

                for det_boxes, det_scores, det_labels in decoded:
                    all_pred_boxes.append(det_boxes)
                    all_pred_scores.append(det_scores)
                    all_pred_labels.append(det_labels)

                num_batches += 1

        # Compute COCO metrics
        coco = compute_coco_map(
            all_pred_boxes, all_pred_scores, all_pred_labels,
            all_gt_boxes, all_gt_labels,
            image_hw, self.num_classes,
        )
        mAP = coco["mAP@0.5:0.95"]
        ap50 = coco["mAP@0.5"]

        model.train()
        return mAP, ap50

    def _decode_v8_predictions(
        self, outputs, B, H_img, W_img,
        make_anchors_fn, dist2bbox_fn, device,
    ):
        """Decode YOLOv8DetectHead DFL-based predictions."""
        bbox_preds = outputs["bbox_preds"]
        cls_preds = outputs["cls_preds"]
        reg_max = 16
        strides = (8, 16, 32)
        strides = strides[: len(bbox_preds)]

        feat_shapes = [(bp.shape[2], bp.shape[3]) for bp in bbox_preds]
        anchor_points, stride_tensor = make_anchors_fn(feat_shapes, strides, 0.5)
        anchor_points = anchor_points.to(device)
        stride_tensor = stride_tensor.to(device)

        all_bbox = []
        all_cls = []
        nc = cls_preds[0].shape[1]

        for bp, cp in zip(bbox_preds, cls_preds):
            _, _, H, W = bp.shape
            n = H * W
            bp_flat = bp.view(B, 4 * reg_max, n).permute(0, 2, 1).contiguous()
            cp_flat = cp.view(B, nc, n).permute(0, 2, 1).contiguous()
            all_bbox.append(bp_flat)
            all_cls.append(cp_flat)

        flat_bbox = torch.cat(all_bbox, dim=1)
        flat_cls = torch.cat(all_cls, dim=1)
        N_total = flat_bbox.shape[1]

        pred_distri = flat_bbox.view(B, N_total * 4, reg_max).softmax(dim=-1)
        proj = torch.arange(reg_max, dtype=torch.float32, device=device)
        pred_dist = (pred_distri * proj).sum(dim=-1).view(B, N_total, 4)  # grid units
        # decode in grid space, then scale to pixel coords
        decoded_boxes = dist2bbox_fn(pred_dist, anchor_points, xywh=False) \
            * stride_tensor.view(1, -1, 1)  # (B, N, 4) xyxy pixel
        cls_scores = flat_cls.sigmoid()

        from torchvision.ops import batched_nms

        conf_thres = self.conf_threshold
        iou_thres = self.iou_threshold
        max_det = self.max_detections

        results = []
        for b_idx in range(B):
            boxes = decoded_boxes[b_idx]  # (N, 4) xyxy on GPU
            scores_mat = cls_scores[b_idx]  # (N, nc) on GPU

            # Clip to image boundary
            boxes[:, 0].clamp_(0, W_img)
            boxes[:, 1].clamp_(0, H_img)
            boxes[:, 2].clamp_(0, W_img)
            boxes[:, 3].clamp_(0, H_img)

            # Max score and class per box
            max_scores, max_labels = scores_mat.max(dim=1)

            # Confidence filter
            mask = max_scores > conf_thres
            if not mask.any():
                results.append((
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                ))
                continue

            boxes_f = boxes[mask]
            scores_f = max_scores[mask]
            labels_f = max_labels[mask]

            # GPU batched NMS
            keep = batched_nms(boxes_f, scores_f, labels_f, iou_thres)
            boxes_f = boxes_f[keep]
            scores_f = scores_f[keep]
            labels_f = labels_f[keep]

            # Top-k
            if len(scores_f) > max_det:
                topk = scores_f.topk(max_det).indices
                boxes_f = boxes_f[topk]
                scores_f = scores_f[topk]
                labels_f = labels_f[topk]

            results.append((
                boxes_f.cpu().numpy().astype(np.float32),
                scores_f.cpu().numpy().astype(np.float32),
                labels_f.cpu().numpy().astype(np.int64),
            ))
        return results

    def _decode_v5_predictions(
        self, outputs, B, H_img, W_img, device,
    ):
        """Decode DetectionHead (YOLOv5-style) predictions."""
        predictions = outputs["predictions"]
        if not isinstance(predictions, list) or len(predictions) == 0:
            return [
                (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                )
                for _ in range(B)
            ]

        num_scales = len(predictions)
        strides = (8, 16, 32)[-num_scales:] if num_scales <= 3 else [8, 16, 32]

        all_decoded_boxes = []
        all_decoded_scores = []
        all_decoded_labels = []

        for scale_idx, pred in enumerate(predictions):
            _, na, no, H, W = pred.shape
            stride = strides[scale_idx]

            gy, gx = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing="ij",
            )
            grid_x = gx.view(1, 1, H, W).expand(B, na, -1, -1)
            grid_y = gy.view(1, 1, H, W).expand(B, na, -1, -1)

            # Only anchor 0 (matches loss simplification)
            a = 0
            tx = pred[:, a, 0, :, :]
            ty = pred[:, a, 1, :, :]
            tw = pred[:, a, 2, :, :]
            th = pred[:, a, 3, :, :]
            obj = pred[:, a, 4, :, :]
            cls_logits = pred[:, a, 5:, :, :]

            cx = (tx.sigmoid() + grid_x[:, 0, :, :]) * stride
            cy = (ty.sigmoid() + grid_y[:, 0, :, :]) * stride
            bw = tw * stride
            bh = th * stride

            x1 = cx - bw / 2
            y1 = cy - bh / 2
            x2 = cx + bw / 2
            y2 = cy + bh / 2

            boxes = torch.stack([x1, y1, x2, y2], dim=-1)
            scores = obj.sigmoid() * cls_logits.sigmoid().max(dim=1).values
            labels = cls_logits.sigmoid().argmax(dim=1)

            all_decoded_boxes.append(boxes.view(B, -1, 4))
            all_decoded_scores.append(scores.view(B, -1))
            all_decoded_labels.append(labels.view(B, -1))

        cat_boxes = torch.cat(all_decoded_boxes, dim=1)
        cat_scores = torch.cat(all_decoded_scores, dim=1)
        cat_labels = torch.cat(all_decoded_labels, dim=1)

        results = []
        for b_idx in range(B):
            boxes_np = cat_boxes[b_idx].cpu().numpy()
            scores_np = cat_scores[b_idx].cpu().numpy()
            labels_np = cat_labels[b_idx].cpu().numpy()

            k = min(self.max_detections, len(scores_np))
            if k > 0:
                topk_idx = np.argpartition(scores_np, -k)[-k:]
                topk_idx = topk_idx[np.argsort(scores_np[topk_idx])[::-1]]
            else:
                topk_idx = np.array([], dtype=np.int64)

            results.append((
                boxes_np[topk_idx].astype(np.float32),
                scores_np[topk_idx].astype(np.float32),
                labels_np[topk_idx].astype(np.int64),
            ))
        return results
