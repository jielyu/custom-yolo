#!/usr/bin/env python3
"""Prediction/inference script for custom YOLO models.

Supports both DFL-based heads (YOLOv8/v10/v12) and anchor-based heads (YOLOv5).
Applies LetterBox preprocessing, DFL decode, NMS postprocessing, reverse
LetterBox mapping, and outputs detection results as JSON.

Usage:
    uv run python scripts/predict.py \\
        --config configs/official_v12n.yaml \\
        --checkpoint checkpoints/best.pt \\
        --images image1.jpg image2.jpg \\
        --conf 0.25 --iou 0.7 \\
        --output predictions.json

    # Batch from file list
    uv run python scripts/predict.py \\
        --config configs/default.yaml \\
        --checkpoint checkpoints/best.pt \\
        --image-list images.txt \\
        --batch-size 4 --device cuda
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import torch
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.model.builder import build_model_from_config
from core.engine.loss import make_anchors, dist2bbox
from core.evaluation.evaluator import _nms_per_class


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO detection on images"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)"
    )
    parser.add_argument(
        "--images", type=str, nargs="*", default=[],
        help="Image file paths (space-separated)",
    )
    parser.add_argument(
        "--image-list", type=str, default=None,
        help="File with one image path per line",
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Inference device (cpu/cuda)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Batch size for inference"
    )
    parser.add_argument(
        "--imgsz", type=int, nargs=2, default=[640, 640],
        help="Input size as H W (default: 640 640)",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="Confidence threshold"
    )
    parser.add_argument(
        "--iou", type=float, default=0.7, help="NMS IoU threshold"
    )
    parser.add_argument(
        "--max-det", type=int, default=300, help="Maximum detections per image"
    )
    parser.add_argument(
        "--output", type=str, default="predictions.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--names", type=str, default=None,
        help="Optional class names file (one per line)",
    )
    args = parser.parse_args()

    if not args.images and not args.image_list:
        parser.error(
            "At least one of --images or --image-list must be provided"
        )

    return args


# ---------------------------------------------------------------------------
# Preprocessing (inline LetterBox + Format, captures meta for reverse mapping)
# ---------------------------------------------------------------------------


def preprocess_image(
    img_path: str, imgsz: Tuple[int, int]
) -> Tuple[torch.Tensor, Dict]:
    """Apply LetterBox resize+pad and Format normalization.

    Matches `LetterBox` + `Format` in core/data/augmentations.py but returns
    the scale/pad metadata needed for reverse mapping.

    Args:
        img_path: Path to input image.
        imgsz: Target (H, W) size.

    Returns:
        (tensor (3, H, W) float32 [0,1], meta dict with scale/left/top/orig_h/orig_w).
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    orig_h, orig_w = img.shape[:2]
    new_h, new_w = imgsz

    # --- LetterBox: scale preserving aspect ratio, then pad to target size ---
    r = min(new_h / orig_h, new_w / orig_w)
    new_unpad_w, new_unpad_h = round(orig_w * r), round(orig_h * r)
    dw = new_w - new_unpad_w
    dh = new_h - new_unpad_h
    dw /= 2
    dh /= 2

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
        img = cv2.resize(
            img, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR
        )

    img = cv2.copyMakeBorder(
        img, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )

    meta = {
        "scale": r,
        "left": left,
        "top": top,
        "orig_h": orig_h,
        "orig_w": orig_w,
    }

    # --- Format: uint8→float32/255, BGR→RGB, HWC→CHW ---
    img = img.astype(np.float32) / 255.0
    img = img[:, :, ::-1]  # BGR → RGB
    img = np.ascontiguousarray(img.transpose(2, 0, 1))
    tensor = torch.from_numpy(img).float()

    return tensor, meta


# ---------------------------------------------------------------------------
# Reverse LetterBox: predicted boxes → original image coordinates
# ---------------------------------------------------------------------------


def reverse_letterbox(boxes: np.ndarray, meta: Dict) -> np.ndarray:
    """Map boxes from LetterBox-padded coordinates back to original image.

    Args:
        boxes: (N, 4) xyxy in LetterBox (padded) coordinates.
        meta: Dict with scale, left, top, orig_h, orig_w.

    Returns:
        (N, 4) xyxy in original image coordinates, clamped to image bounds.
    """
    scale = meta["scale"]
    left = meta["left"]
    top = meta["top"]
    orig_h = meta["orig_h"]
    orig_w = meta["orig_w"]

    boxes = boxes.copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale

    boxes[:, 0] = np.clip(boxes[:, 0], 0, orig_w)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, orig_h)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, orig_w)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, orig_h)

    return boxes


# ---------------------------------------------------------------------------
# DFL decode + NMS (v8/v10/v12 heads)
# ---------------------------------------------------------------------------


def decode_v8_predictions(
    bbox_preds: List[torch.Tensor],
    cls_preds: List[torch.Tensor],
    imgsz: Tuple[int, int],
    conf_thres: float,
    iou_thres: float,
    max_det: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode v8/v10/v12 DFL predictions → per-image (boxes, scores, labels).

    Matches evaluator.py:_decode_v8_predictions().

    Args:
        bbox_preds: List of (B, 4*reg_max, H, W) per scale.
        cls_preds: List of (B, nc, H, W) per scale.
        imgsz: (H, W) input size.
        conf_thres: Confidence threshold.
        iou_thres: NMS IoU threshold.
        max_det: Max detections per image.

    Returns:
        List of (boxes_xyxy, scores, labels) per image (numpy arrays).
    """
    B = bbox_preds[0].shape[0]
    device = bbox_preds[0].device
    reg_max = 16
    num_scales = len(bbox_preds)
    # Infer strides from feature map shape (square input assumed)
    strides = tuple(imgsz[0] // bbox_preds[i].shape[2] for i in range(num_scales))
    nc = cls_preds[0].shape[1]
    H_img, W_img = imgsz

    feat_shapes = [(bp.shape[2], bp.shape[3]) for bp in bbox_preds]
    anchor_points, stride_tensor = make_anchors(feat_shapes, strides, 0.5)
    anchor_points = anchor_points.to(device)
    stride_tensor = stride_tensor.to(device)

    # Flatten and concatenate scales
    all_bbox = []
    all_cls = []
    for bp, cp in zip(bbox_preds, cls_preds):
        _, _, H, W = bp.shape
        n = H * W
        bp_f = bp.view(B, 4 * reg_max, n).permute(0, 2, 1).contiguous()
        cp_f = cp.view(B, nc, n).permute(0, 2, 1).contiguous()
        all_bbox.append(bp_f)
        all_cls.append(cp_f)

    flat_bbox = torch.cat(all_bbox, dim=1)  # (B, N_total, 4*reg_max)
    flat_cls = torch.cat(all_cls, dim=1)    # (B, N_total, nc)
    N_total = flat_bbox.shape[1]

    # DFL decode: softmax → weighted sum → dist2bbox → scale to pixel
    pred_distri = flat_bbox.view(B, N_total * 4, reg_max).softmax(dim=-1)
    proj = torch.arange(reg_max, dtype=torch.float32, device=device)
    pred_dist = (pred_distri * proj).sum(dim=-1).view(B, N_total, 4)  # grid units
    decoded_boxes = (
        dist2bbox(pred_dist, anchor_points, xywh=False)
        * stride_tensor.view(1, -1, 1)
    )  # (B, N, 4) pixel xyxy
    cls_scores = flat_cls.sigmoid()  # (B, N_total, nc)

    results = []
    for b in range(B):
        boxes = decoded_boxes[b]  # (N_total, 4)
        scores_all = cls_scores[b]  # (N_total, nc)

        # Clamp to LetterBox image bounds
        boxes[:, 0].clamp_(0, W_img)
        boxes[:, 1].clamp_(0, H_img)
        boxes[:, 2].clamp_(0, W_img)
        boxes[:, 3].clamp_(0, H_img)

        boxes_np, scores_np, labels_np = _nms_per_class(
            boxes, scores_all, nc, conf_thres, iou_thres, max_det
        )
        results.append((boxes_np, scores_np, labels_np))

    return results


# ---------------------------------------------------------------------------
# Anchor-based decode + NMS (v5 heads)
# ---------------------------------------------------------------------------


def decode_v5_predictions(
    predictions: List[torch.Tensor],
    imgsz: Tuple[int, int],
    conf_thres: float,
    iou_thres: float,
    max_det: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode v5 anchor-based predictions → per-image (boxes, scores, labels).

    Matches evaluator.py:_decode_v5_predictions().

    Args:
        predictions: List of (B, na, 5+nc, H, W) per scale.
        imgsz: (H, W) input size.
        conf_thres: Confidence threshold.
        iou_thres: NMS IoU threshold.
        max_det: Max detections per image.

    Returns:
        List of (boxes_xyxy, scores, labels) per image (numpy arrays).
    """
    B = predictions[0].shape[0]
    device = predictions[0].device
    num_scales = len(predictions)
    strides = (8, 16, 32)[-num_scales:] if num_scales <= 3 else [8, 16, 32]
    H_img, W_img = imgsz

    all_boxes = []
    all_scores = []
    all_labels = []

    for scale_idx, pred in enumerate(predictions):
        # pred: (B, na, 5+nc, H, W)
        _, _, _, H, W = pred.shape
        stride = strides[scale_idx]

        gy, gx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )

        # Decode only anchor 0 (simplified, matches loss.py)
        a = 0
        tx, ty = pred[:, a, 0], pred[:, a, 1]
        tw, th = pred[:, a, 2], pred[:, a, 3]
        obj = pred[:, a, 4]
        cls_logits = pred[:, a, 5:]

        cx = (tx.sigmoid() + gx.view(1, 1, H, W)) * stride
        cy = (ty.sigmoid() + gy.view(1, 1, H, W)) * stride
        bw_h = tw * stride
        bh_h = th * stride

        x1 = cx - bw_h / 2
        y1 = cy - bh_h / 2
        x2 = cx + bw_h / 2
        y2 = cy + bh_h / 2

        scores_scale = obj.sigmoid() * cls_logits.sigmoid().max(dim=1).values
        labels_scale = cls_logits.sigmoid().argmax(dim=1)

        all_boxes.append(
            torch.stack([x1, y1, x2, y2], dim=-1).view(B, -1, 4)
        )
        all_scores.append(scores_scale.view(B, -1))
        all_labels.append(labels_scale.view(B, -1))

    cat_boxes = torch.cat(all_boxes, dim=1)  # (B, N, 4)
    cat_scores = torch.cat(all_scores, dim=1)  # (B, N)
    cat_labels = torch.cat(all_labels, dim=1)  # (B, N)

    results = []
    for b in range(B):
        boxes_np = cat_boxes[b].cpu().numpy()
        scores_np = cat_scores[b].cpu().numpy()
        labels_np = cat_labels[b].cpu().numpy()

        # Clamp to image bounds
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

        # Sort descending by score
        order = np.argsort(scores_np)[::-1]
        boxes_np = boxes_np[order]
        scores_np = scores_np[order]
        labels_np = labels_np[order]

        # Class-aware NMS (numpy, matches evaluator.py)
        keep = []
        suppressed = np.zeros(len(boxes_np), dtype=bool)
        for i in range(len(boxes_np)):
            if suppressed[i]:
                continue
            keep.append(i)
            if len(keep) >= max_det:
                break
            if i + 1 < len(boxes_np):
                # Compute IoU with remaining candidates
                x1 = np.maximum(boxes_np[i, 0], boxes_np[i + 1:, 0])
                y1 = np.maximum(boxes_np[i, 1], boxes_np[i + 1:, 1])
                x2 = np.minimum(boxes_np[i, 2], boxes_np[i + 1:, 2])
                y2 = np.minimum(boxes_np[i, 3], boxes_np[i + 1:, 3])
                inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
                area_i = (
                    (boxes_np[i, 2] - boxes_np[i, 0])
                    * (boxes_np[i, 3] - boxes_np[i, 1])
                )
                area_j = (
                    (boxes_np[i + 1:, 2] - boxes_np[i + 1:, 0])
                    * (boxes_np[i + 1:, 3] - boxes_np[i + 1:, 1])
                )
                ious = inter / (area_i + area_j - inter + 1e-7)
                same_class = labels_np[i + 1:] == labels_np[i]
                suppressed[i + 1:] |= (ious > iou_thres) & same_class

        keep = np.array(keep)
        results.append((
            boxes_np[keep].astype(np.float32),
            scores_np[keep].astype(np.float32),
            labels_np[keep].astype(np.int64),
        ))

    return results


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def load_class_names(names_path: Optional[str]) -> Optional[List[str]]:
    """Load class names from file (one per line)."""
    if names_path is None:
        return None
    with open(names_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def collect_image_paths(
    images: List[str], image_list: Optional[str]
) -> List[str]:
    """Combine --images and --image-list into a unified path list."""
    paths = list(images)
    if image_list:
        with open(image_list, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    paths.append(line)
    return paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    imgsz = tuple(args.imgsz)  # (H, W)

    # --- Collect image paths ---
    image_paths = collect_image_paths(args.images, args.image_list)
    if not image_paths:
        print("Error: No images to process.", file=sys.stderr)
        sys.exit(1)

    print(f"Processing {len(image_paths)} image(s)...")

    # --- Load config & build model ---
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print("Building model from config...")
    model = build_model_from_config(config)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {num_params:,}")

    # --- Load checkpoint ---
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])

    # --- Prepare device ---
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"Running on {device}")

    # --- Load class names ---
    class_names = load_class_names(args.names)
    if class_names:
        print(f"Loaded {len(class_names)} class names")

    # --- Preprocess all images ---
    tensors = []
    metas = []
    for img_path in image_paths:
        tensor, meta = preprocess_image(img_path, imgsz)
        tensors.append(tensor)
        metas.append(meta)

    # --- Batch inference + decode ---
    all_results = []
    batch_size = args.batch_size

    for start in range(0, len(tensors), batch_size):
        end = min(start + batch_size, len(tensors))
        batch_tensors = tensors[start:end]
        batch_metas = metas[start:end]
        batch_paths = image_paths[start:end]

        batch_input = torch.stack(batch_tensors).to(device)

        with torch.no_grad():
            outputs = model(batch_input)

        # Dispatch decoding based on output format
        if "bbox_preds" in outputs and "cls_preds" in outputs:
            decoded = decode_v8_predictions(
                outputs["bbox_preds"],
                outputs["cls_preds"],
                imgsz,
                args.conf,
                args.iou,
                args.max_det,
            )
        elif "predictions" in outputs:
            decoded = decode_v5_predictions(
                outputs["predictions"],
                imgsz,
                args.conf,
                args.iou,
                args.max_det,
            )
        else:
            print(
                f"Warning: Unknown output format. Keys: {list(outputs.keys())}",
                file=sys.stderr,
            )
            decoded = [
                (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                )
                for _ in range(len(batch_paths))
            ]

        # Reverse LetterBox per image and build results
        for i, (boxes, scores, labels) in enumerate(decoded):
            meta = batch_metas[i]
            img_path = batch_paths[i]

            if len(boxes) > 0:
                boxes_orig = reverse_letterbox(boxes, meta)
            else:
                boxes_orig = boxes

            detections = []
            for j in range(len(boxes_orig)):
                det = {
                    "bbox": [round(x, 2) for x in boxes_orig[j].tolist()],
                    "score": round(float(scores[j]), 6),
                    "class_id": int(labels[j]),
                }
                if class_names and det["class_id"] < len(class_names):
                    det["class_name"] = class_names[det["class_id"]]
                detections.append(det)

            all_results.append({
                "image_path": os.path.abspath(img_path),
                "original_size": [meta["orig_h"], meta["orig_w"]],
                "detections": detections,
            })

        if device.type == "cuda":
            torch.cuda.synchronize()

    # --- Save JSON ---
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {args.output}")
    print(f"Images processed: {len(all_results)}")
    total_dets = sum(len(r["detections"]) for r in all_results)
    print(f"Total detections: {total_dets}")
    if total_dets > 0:
        avg_dets = total_dets / len(all_results)
        print(f"Average per image: {avg_dets:.1f}")


if __name__ == "__main__":
    main()
