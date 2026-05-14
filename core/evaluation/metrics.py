"""COCO-format mAP computation using pycocotools."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def compute_coco_map(
    pred_boxes: List[np.ndarray],
    pred_scores: List[np.ndarray],
    pred_labels: List[np.ndarray],
    gt_boxes: List[np.ndarray],
    gt_labels: List[np.ndarray],
    image_size: Tuple[int, int],
    num_classes: int,
) -> Dict[str, float]:
    """Compute COCO-style mAP metrics using pycocotools.

    Args:
        pred_boxes: Per-image (N_i, 4) predicted boxes in xyxy absolute coords.
        pred_scores: Per-image (N_i,) confidence scores.
        pred_labels: Per-image (N_i,) class IDs (0-based).
        gt_boxes: Per-image (M_i, 4) ground truth boxes in xyxy absolute coords.
        gt_labels: Per-image (M_i,) class IDs (0-based).
        image_size: (H, W) of evaluation images.
        num_classes: Number of classes.

    Returns:
        Dict with keys: mAP@0.5:0.95, mAP@0.5, mAP@0.75, mAP_small, mAP_medium,
        mAP_large, AR@1, AR@10, AR@100. All values are 0.0 when no predictions or
        ground truths are available.
    """
    empty_result = {
        "mAP@0.5:0.95": 0.0,
        "mAP@0.5": 0.0,
        "mAP@0.75": 0.0,
        "mAP_small": 0.0,
        "mAP_medium": 0.0,
        "mAP_large": 0.0,
        "AR@1": 0.0,
        "AR@10": 0.0,
        "AR@100": 0.0,
    }

    coco_pred = _build_coco_predictions(
        pred_boxes, pred_scores, pred_labels, image_size
    )
    coco_gt = _build_coco_ground_truth(
        gt_boxes, gt_labels, image_size, num_classes
    )

    if not coco_pred or not coco_gt["annotations"]:
        return empty_result

    try:
        gt_dataset = COCO()
        gt_dataset.dataset = coco_gt
        gt_dataset.createIndex()

        pred_dataset = gt_dataset.loadRes(coco_pred)

        coco_eval = COCOeval(gt_dataset, pred_dataset, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats  # 12-element array

        return {
            "mAP@0.5:0.95": float(stats[0]),
            "mAP@0.5": float(stats[1]),
            "mAP@0.75": float(stats[2]),
            "mAP_small": float(stats[3]),
            "mAP_medium": float(stats[4]),
            "mAP_large": float(stats[5]),
            "AR@1": float(stats[6]),
            "AR@10": float(stats[7]),
            "AR@100": float(stats[8]),
        }
    except (IndexError, KeyError, Exception):
        return empty_result


def _build_coco_predictions(
    pred_boxes: List[np.ndarray],
    pred_scores: List[np.ndarray],
    pred_labels: List[np.ndarray],
    image_size: Tuple[int, int],
) -> List[dict]:
    """Build COCO-format prediction list from per-image arrays.

    Filters invalid boxes (area <= 0) and invalid scores (<= 0).
    Converts xyxy to xywh format.
    """
    predictions = []
    for img_id, (boxes, scores, labels) in enumerate(
        zip(pred_boxes, pred_scores, pred_labels)
    ):
        if boxes.size == 0:
            continue
        # Convert xyxy → xywh
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        bw = x2 - x1
        bh = y2 - y1

        # Filter invalid boxes
        valid = (bw > 0) & (bh > 0) & (scores > 0)
        x1 = x1[valid]
        y1 = y1[valid]
        bw = bw[valid]
        bh = bh[valid]
        scores = scores[valid]
        labels = labels[valid]

        for i in range(len(scores)):
            predictions.append({
                "image_id": img_id,
                "category_id": int(labels[i]),
                "bbox": [float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])],
                "score": float(scores[i]),
            })

    return predictions


def _build_coco_ground_truth(
    gt_boxes: List[np.ndarray],
    gt_labels: List[np.ndarray],
    image_size: Tuple[int, int],
    num_classes: int,
) -> dict:
    """Build COCO-format ground truth dict from per-image arrays.

    Filters out padded/invalid labels (label < 0).
    Converts xyxy to xywh format.
    """
    h, w = image_size

    images = []
    annotations = []
    ann_id = 1

    for img_id, (boxes, labels) in enumerate(zip(gt_boxes, gt_labels)):
        images.append({
            "id": img_id,
            "width": w,
            "height": h,
        })

        if boxes.size == 0:
            continue

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        bw = x2 - x1
        bh = y2 - y1

        for i in range(len(labels)):
            cls_id = int(labels[i])
            if cls_id < 0:
                continue
            if bw[i] <= 0 or bh[i] <= 0:
                continue

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls_id,
                "bbox": [float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])],
                "area": float(bw[i] * bh[i]),
                "iscrowd": 0,
            })
            ann_id += 1

    categories = [
        {"id": c, "name": str(c)} for c in range(num_classes)
    ]

    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
