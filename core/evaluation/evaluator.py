"""Independent evaluator for model performance assessment."""

import time
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

from core.evaluation.metrics import compute_coco_map


def _bbox_iou_numpy(box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two boxes (numpy, xyxy format).

    Args:
        box1: (..., 4)
        box2: (N, 4)

    Returns:
        iou: (..., N) float array.
    """
    x1 = np.maximum(box1[..., 0:1], box2[..., 0])
    y1 = np.maximum(box1[..., 1:2], box2[..., 1])
    x2 = np.minimum(box1[..., 2:3], box2[..., 2])
    y2 = np.minimum(box1[..., 3:4], box2[..., 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (box1[..., 2] - box1[..., 0]) * (box1[..., 3] - box1[..., 1])
    area2 = (box2[..., 2] - box2[..., 0]) * (box2[..., 3] - box2[..., 1])
    union = area1[..., None] + area2 - inter + 1e-7
    return inter / union


def _nms_per_class(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    nc: int,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class NMS on decoded predictions, matching official ultralytics.

    Args:
        boxes: (N, 4) tensor xyxy, already clamped to image bounds.
        scores: (N, nc) tensor, sigmoid already applied.
        nc: number of classes.
        conf_thres: confidence threshold per class.
        iou_thres: IoU threshold for NMS.
        max_det: maximum detections per image.

    Returns:
        boxes_np: (M, 4) numpy xyxy.
        scores_np: (M,) numpy float.
        labels_np: (M,) numpy int.
    """
    boxes_np = boxes.detach().cpu().numpy()
    scores_all = scores.detach().cpu().numpy()

    all_boxes = []
    all_scores = []
    all_labels = []

    for c in range(nc):
        cls_scores = scores_all[:, c]
        mask = cls_scores > conf_thres
        if not mask.any():
            continue

        cls_boxes = boxes_np[mask]
        cls_scores_f = cls_scores[mask]

        # Sort descending by score
        order = np.argsort(cls_scores_f)[::-1]
        cls_boxes = cls_boxes[order]
        cls_scores_f = cls_scores_f[order]

        # NMS: greedily keep highest-score box, suppress overlaps
        keep = []
        suppressed = np.zeros(len(cls_boxes), dtype=bool)
        for i in range(len(cls_boxes)):
            if suppressed[i]:
                continue
            keep.append(i)
            if i + 1 < len(cls_boxes):
                ious = _bbox_iou_numpy(cls_boxes[i:i + 1], cls_boxes[i + 1:])
                suppressed[i + 1:] |= (ious[0] > iou_thres)

        if keep:
            keep = np.array(keep)
            all_boxes.append(cls_boxes[keep])
            all_scores.append(cls_scores_f[keep])
            all_labels.append(np.full(len(keep), c, dtype=np.int64))

    if not all_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    all_boxes = np.concatenate(all_boxes)
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)

    # Global top-k
    if len(all_scores) > max_det:
        topk = np.argpartition(all_scores, -max_det)[-max_det:]
        topk = topk[np.argsort(all_scores[topk])[::-1]]
        all_boxes = all_boxes[topk]
        all_scores = all_scores[topk]
        all_labels = all_labels[topk]

    return all_boxes, all_scores, all_labels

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
            Dict with keys: accuracy, map (mAP@0.5:0.95), map50, map75, fps,
            inference_time_ms, num_params, flops, report.
        """
        self.model.eval()

        all_preds = []
        all_targets = []

        # COCO-format collection: per-image arrays
        all_gt_boxes: List[np.ndarray] = []
        all_gt_labels: List[np.ndarray] = []
        all_pred_boxes: List[np.ndarray] = []
        all_pred_scores: List[np.ndarray] = []
        all_pred_labels: List[np.ndarray] = []
        image_size: Tuple[int, int] = (640, 640)  # default fallback

        with torch.no_grad():
            for batch in data_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                image = batch["image"]
                labels = batch.get("labels")
                bboxes = batch.get("bboxes")

                outputs = self.model(image)

                # --- Classification (keep existing logic) ---
                if 'cls_preds' in outputs:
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
                    batch_preds = outputs.argmax(dim=1)

                all_preds.append(batch_preds.cpu())
                if labels is not None:
                    sample_labels = labels[:, 0] if labels.dim() > 1 else labels
                    all_targets.append(sample_labels.cpu())

                # --- Detection: collect per-image GT and predictions ---
                B = image.shape[0]
                _, _, H_img, W_img = image.shape
                image_size = (H_img, W_img)

                # Collect per-image ground truth
                for b_idx in range(B):
                    if bboxes is not None and labels is not None:
                        gt_box = bboxes[b_idx].cpu().numpy()
                        gt_lbl = labels[b_idx].cpu().numpy()
                        valid = gt_lbl >= 0
                        all_gt_boxes.append(gt_box[valid])
                        all_gt_labels.append(gt_lbl[valid])
                    else:
                        all_gt_boxes.append(np.zeros((0, 4), dtype=np.float32))
                        all_gt_labels.append(np.zeros((0,), dtype=np.int64))

                # Decode predictions per image
                decoded = self._decode_predictions(outputs, image_size)
                for det_boxes, det_scores, det_labels in decoded:
                    all_pred_boxes.append(det_boxes)
                    all_pred_scores.append(det_scores)
                    all_pred_labels.append(det_labels)

        preds = torch.cat(all_preds) if all_preds else torch.tensor([])
        targets = torch.cat(all_targets) if all_targets else torch.tensor([])

        metrics = {}

        # Accuracy
        if len(preds) > 0 and len(targets) > 0:
            correct = (preds == targets).sum().item()
            metrics["accuracy"] = correct / len(targets)
        else:
            metrics["accuracy"] = 0.0

        # COCO mAP
        coco_metrics = compute_coco_map(
            all_pred_boxes, all_pred_scores, all_pred_labels,
            all_gt_boxes, all_gt_labels,
            image_size, num_classes,
        )
        metrics["map"] = coco_metrics["mAP@0.5:0.95"]  # keep "map" for backward compat
        metrics["map50"] = coco_metrics["mAP@0.5"]
        metrics["map75"] = coco_metrics["mAP@0.75"]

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

    def _decode_predictions(
        self, outputs: Dict[str, Any], image_size: Tuple[int, int]
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decode model outputs to per-image (boxes, scores, labels) tuples.

        Supports both YOLOv8DetectHead (bbox_preds/cls_preds) and
        DetectionHead (predictions) output formats.

        Args:
            outputs: Model output dict.
            image_size: (H, W) of input images.

        Returns:
            List of (boxes_xyxy, scores, labels) per image, each numpy.
        """
        H_img, W_img = image_size

        if "bbox_preds" in outputs and "cls_preds" in outputs:
            return self._decode_v8_predictions(outputs, H_img, W_img)
        elif "predictions" in outputs:
            return self._decode_v5_predictions(outputs, H_img, W_img)
        else:
            # Fallback: return empty per-image
            B = 1
            for v in outputs.values():
                if isinstance(v, list) and len(v) > 0:
                    B = v[0].shape[0]
                    break
            return [
                (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32),
                 np.zeros((0,), dtype=np.int64))
                for _ in range(B)
            ]

    def _decode_v8_predictions(
        self, outputs: Dict[str, Any], H_img: int, W_img: int
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decode YOLOv8DetectHead DFL-based predictions with NMS.

        Applies per-class NMS matching the official ultralytics pipeline:
        DFL decode → sigmoid scores → conf filter → per-class NMS → top-300.
        """
        from core.engine.loss import make_anchors, dist2bbox

        bbox_preds = outputs["bbox_preds"]
        cls_preds = outputs["cls_preds"]
        B = bbox_preds[0].shape[0]
        device = bbox_preds[0].device
        reg_max = 16
        strides = (8, 16, 32)
        strides = strides[: len(bbox_preds)]

        feat_shapes = [(bp.shape[2], bp.shape[3]) for bp in bbox_preds]
        anchor_points, stride_tensor = make_anchors(feat_shapes, strides, 0.5)
        anchor_points = anchor_points.to(device)
        stride_tensor = stride_tensor.to(device)

        all_bbox = []
        all_cls = []
        nc = cls_preds[0].shape[1]

        for i, (bp, cp) in enumerate(zip(bbox_preds, cls_preds)):
            _, _, H, W = bp.shape
            n = H * W
            bp_flat = bp.view(B, 4 * reg_max, n).permute(0, 2, 1).contiguous()
            cp_flat = cp.view(B, nc, n).permute(0, 2, 1).contiguous()
            all_bbox.append(bp_flat)
            all_cls.append(cp_flat)

        flat_bbox = torch.cat(all_bbox, dim=1)  # (B, N_total, 4*reg_max)
        flat_cls = torch.cat(all_cls, dim=1)  # (B, N_total, nc)
        N_total = flat_bbox.shape[1]

        # DFL decode
        pred_distri = flat_bbox.view(B, N_total * 4, reg_max).softmax(dim=-1)
        proj = torch.arange(reg_max, dtype=torch.float32, device=device)
        pred_dist = (pred_distri * proj).sum(dim=-1).view(B, N_total, 4)  # grid units
        # decode in grid space, then scale to pixel coords
        decoded_boxes = dist2bbox(pred_dist, anchor_points, xywh=False) \
            * stride_tensor.view(1, -1, 1)  # (B, N, 4) xyxy pixel
        cls_scores = flat_cls.sigmoid()  # (B, N, nc)

        # NMS parameters (matching official defaults)
        conf_thres = 0.001
        iou_thres = 0.7
        max_det = 300

        results = []
        for b_idx in range(B):
            boxes = decoded_boxes[b_idx]  # (N, 4) xyxy
            scores_all = cls_scores[b_idx]  # (N, nc)

            # Clip boxes to image boundary
            boxes[:, 0].clamp_(0, W_img)
            boxes[:, 1].clamp_(0, H_img)
            boxes[:, 2].clamp_(0, W_img)
            boxes[:, 3].clamp_(0, H_img)

            boxes_np, scores_np, labels_np = _nms_per_class(
                boxes, scores_all, nc, conf_thres, iou_thres, max_det
            )

            results.append((
                boxes_np.astype(np.float32),
                scores_np.astype(np.float32),
                labels_np.astype(np.int64),
            ))

        return results

    def _decode_v5_predictions(
        self, outputs: Dict[str, Any], H_img: int, W_img: int
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decode DetectionHead (YOLOv5-style anchor-based) predictions with NMS."""
        predictions = outputs["predictions"]
        if not isinstance(predictions, list) or len(predictions) == 0:
            return [
                (np.zeros((0, 4), dtype=np.float32),
                 np.zeros((0,), dtype=np.float32),
                 np.zeros((0,), dtype=np.int64))
            ]

        B = predictions[0].shape[0]
        device = predictions[0].device
        num_scales = len(predictions)
        strides = (8, 16, 32)[-num_scales:] if num_scales <= 3 else [8, 16, 32]

        all_decoded_boxes = []
        all_decoded_scores = []
        all_decoded_labels = []

        for scale_idx, pred in enumerate(predictions):
            # pred: (B, na, 5+nc, H, W)
            _, na, no, H, W = pred.shape
            nc = no - 5
            stride = strides[scale_idx]

            # Build grid
            gy, gx = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing="ij",
            )
            grid_x = gx.view(1, 1, H, W).expand(B, na, -1, -1)
            grid_y = gy.view(1, 1, H, W).expand(B, na, -1, -1)

            # Decode boxes (only anchor 0 as in loss)
            a = 0
            tx = pred[:, a, 0, :, :]  # (B, H, W)
            ty = pred[:, a, 1, :, :]
            tw = pred[:, a, 2, :, :]
            th = pred[:, a, 3, :, :]
            obj = pred[:, a, 4, :, :]  # (B, H, W)
            cls_logits = pred[:, a, 5:, :, :]  # (B, nc, H, W)

            cx = (tx.sigmoid() + grid_x[:, 0, :, :]) * stride
            cy = (ty.sigmoid() + grid_y[:, 0, :, :]) * stride
            bw_h = tw * stride
            bh_h = th * stride

            # xywh → xyxy
            x1 = cx - bw_h / 2
            y1 = cy - bh_h / 2
            x2 = cx + bw_h / 2
            y2 = cy + bh_h / 2

            boxes = torch.stack([x1, y1, x2, y2], dim=-1)  # (B, H, W, 4)
            scores = obj.sigmoid() * cls_logits.sigmoid().max(dim=1).values  # (B, H, W)
            labels = cls_logits.sigmoid().argmax(dim=1)  # (B, H, W)

            all_decoded_boxes.append(boxes.view(B, -1, 4))
            all_decoded_scores.append(scores.view(B, -1))
            all_decoded_labels.append(labels.view(B, -1))

        # Concatenate all scales
        cat_boxes = torch.cat(all_decoded_boxes, dim=1)  # (B, N, 4)
        cat_scores = torch.cat(all_decoded_scores, dim=1)  # (B, N)
        cat_labels = torch.cat(all_decoded_labels, dim=1)  # (B, N)

        conf_thres = 0.001
        iou_thres = 0.7
        max_det = 300

        results = []
        for b_idx in range(B):
            boxes_np = cat_boxes[b_idx].cpu().numpy()
            scores_np = cat_scores[b_idx].cpu().numpy()
            labels_np = cat_labels[b_idx].cpu().numpy()

            # Clip to image
            boxes_np[:, 0] = np.clip(boxes_np[:, 0], 0, W_img)
            boxes_np[:, 1] = np.clip(boxes_np[:, 1], 0, H_img)
            boxes_np[:, 2] = np.clip(boxes_np[:, 2], 0, W_img)
            boxes_np[:, 3] = np.clip(boxes_np[:, 3], 0, H_img)

            # Confidence filter
            mask = scores_np > conf_thres
            boxes_np = boxes_np[mask]
            scores_np = scores_np[mask]
            labels_np = labels_np[mask]

            if len(scores_np) == 0:
                results.append((
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                ))
                continue

            # Sort descending
            order = np.argsort(scores_np)[::-1]
            boxes_np = boxes_np[order]
            scores_np = scores_np[order]
            labels_np = labels_np[order]

            # Class-respecting NMS
            keep = []
            suppressed = np.zeros(len(boxes_np), dtype=bool)
            for i in range(len(boxes_np)):
                if suppressed[i]:
                    continue
                keep.append(i)
                if len(keep) >= max_det:
                    break
                if i + 1 < len(boxes_np):
                    ious = _bbox_iou_numpy(boxes_np[i:i + 1], boxes_np[i + 1:])
                    same_class = labels_np[i + 1:] == labels_np[i]
                    suppressed[i + 1:] |= (ious[0] > iou_thres) & same_class

            keep = np.array(keep)
            results.append((
                boxes_np[keep].astype(np.float32),
                scores_np[keep].astype(np.float32),
                labels_np[keep].astype(np.int64),
            ))

        return results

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
            f"  mAP@0.5:0.95:    {metrics.get('map', 0):.4f}",
            f"  mAP@0.5:         {metrics.get('map50', 0):.4f}",
            f"  mAP@0.75:        {metrics.get('map75', 0):.4f}",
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
