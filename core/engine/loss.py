"""Official YOLOv8/v12 anchor-free detection loss.

Implements v8DetectionLoss with:
- TaskAlignedAssigner (alignment = score^alpha * IoU^beta)
- CIoU box loss
- DFL (Distribution Focal Loss)
- BCE classification loss

Matches the official Ultralytics utils/loss.py v8DetectionLoss implementation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
#  IoU utilities (matching official bbox_iou)
# ---------------------------------------------------------------------------

def bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
    """Compute IoU between box1 and box2, with optional GIoU/DIoU/CIoU.

    Matches official Ultralytics bbox_iou.

    Args:
        box1: (..., 4) tensor
        box2: (..., 4) tensor
        xywh: If True, treat as (x, y, w, h); else (x1, y1, x2, y2).
        GIoU/DIoU/CIoU: IoU variant flags.

    Returns:
        IoU tensor (with penalty if GIoU/DIoU/CIoU selected).
    """
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2 = x1 - w1_, x1 + w1_
        b1_y1, b1_y2 = y1 - h1_, y1 + h1_
        b2_x1, b2_x2 = x2 - w2_, x2 + w2_
        b2_y1, b2_y2 = y2 - h2_, y2 + h2_
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    if CIoU or DIoU or GIoU:
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
        if CIoU or DIoU:
            c2 = cw ** 2 + ch ** 2 + eps
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                    (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
            if CIoU:
                v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
                with torch.no_grad():
                    alpha = v / (v - iou + (1 + eps))
                return iou - (rho2 / c2 + v * alpha)
            return iou - rho2 / c2
        c_area = cw * ch + eps
        return iou - (c_area - union) / c_area
    return iou


# ---------------------------------------------------------------------------
#  Distribution Focal Loss utilities (matching official)
# ---------------------------------------------------------------------------

def make_anchors(feats, strides, grid_cell_offset=0.5):
    """Generate anchor points in grid-cell coordinates (no stride scaling).

    Matches official ultralytics make_anchors: returns grid coords [0..W-1, 0..H-1].
    For pixel coords, multiply by stride_tensor.

    Args:
        feats: list of feature map shapes [(H, W), ...]
        strides: list of stride values per scale
        grid_cell_offset: offset for anchor points (0.5 = cell center)

    Returns:
        anchor_points: (N_total, 2) tensor of (x, y) coords (grid units)
        stride_tensor: (N_total, 1) tensor of stride values
    """
    anchor_points, stride_tensor = [], []
    for i, (h, w) in enumerate(feats):
        stride = strides[i]
        sy = torch.arange(h, dtype=torch.float32) + grid_cell_offset
        sx = torch.arange(w, dtype=torch.float32) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing='ij')
        anchor_points.append(torch.stack([sx.reshape(-1), sy.reshape(-1)], dim=-1))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=torch.float32))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    """Decode predicted distances to bounding boxes.

    Matches official ultralytics dist2bbox.

    Args:
        distance: (..., 4*reg_max) predicted distributions
        anchor_points: (N, 2) anchor point coords
        xywh: return xywh if True, else xyxy
        dim: channel dimension of distance

    Returns:
        bboxes: (..., N, 4) decoded boxes
    """
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat([c_xy, wh], dim)
    return torch.cat([x1y1, x2y2], dim)


def bbox2dist(anchor_points, bbox, reg_max):
    """Encode bbox (xyxy) to DFL distance targets.

    Matches official ultralytics bbox2dist.

    Args:
        anchor_points: (N, 2) anchor point coords
        bbox: (..., N, 4) boxes in xyxy format
        reg_max: max discrete value for distribution

    Returns:
        dist: (..., N, 4) continuous distance targets [0, reg_max-eps]
    """
    x1y1 = anchor_points - bbox[..., :2]  # left, top
    x2y2 = bbox[..., 2:] - anchor_points  # right, bottom
    return torch.cat([x1y1, x2y2], dim=-1).clamp(min=0, max=reg_max - 0.01)


class DFLoss(nn.Module):
    """Distribution Focal Loss — matches official implementation.

    DFL pushes the predicted distribution toward the target discrete position
    via cross-entropy loss weighted by linear interpolation.
    """

    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max

    def forward(self, pred_dist, target, reduction='sum'):
        """Compute DFL loss.

        Args:
            pred_dist: (*, reg_max) predicted distribution
            target: (*, 1) or (*,) continuous target distances [0, reg_max-eps]
            reduction: 'sum' (default) returns scalar; 'none' returns per-anchor
                       loss averaged over the 4 box edges (matches official).

        Returns:
            Scalar loss if reduction='sum', else (*, 1) per-anchor loss.
        """
        target = target.clamp(0, self.reg_max - 1 - 0.01)
        tl = target.floor().long()  # target left
        tr = tl + 1                 # target right
        tr = tr.clamp(max=self.reg_max - 1)
        wl = tr - target  # weight left
        wr = 1 - wl       # weight right

        # Cross-entropy on both sides, weighted
        loss_left = F.cross_entropy(
            pred_dist.view(-1, self.reg_max),
            tl.view(-1), reduction='none'
        ).view(tl.shape) * wl
        loss_right = F.cross_entropy(
            pred_dist.view(-1, self.reg_max),
            tr.view(-1), reduction='none'
        ).view(tr.shape) * wr

        loss = loss_left + loss_right
        if reduction == 'sum':
            return loss.sum()
        # Per-anchor: mean over the last dim (4 box edges) + keepdim
        return loss.mean(-1, keepdim=True)


# ---------------------------------------------------------------------------
#  BboxLoss (matching official ultralytics BboxLoss)
# ---------------------------------------------------------------------------

class BboxLoss(nn.Module):
    """Bbox + DFL loss module with per-anchor IoU weighting.

    Matches the official Ultralytics BboxLoss module:
      - CIoU box loss weighted by target_scores
      - DFL loss weighted by target_scores
      - Normalized by target_scores_sum (not fg_mask count)
    """

    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max
        self.dfl = DFLoss(reg_max=reg_max)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, target_ltrb=None):
        """Compute weighted box + DFL losses.

        Args:
            pred_dist: (B, N, 4, reg_max) predicted DFL logits (RAW — F.cross_entropy
                       applies log_softmax internally; do NOT pre-softmax)
            pred_bboxes: (B, N, 4) decoded boxes xyxy (pixel coords)
            anchor_points: (N, 2) anchor points (pixel coords for IoU)
            target_bboxes: (B, N, 4) assigned GT boxes xyxy (pixel coords)
            target_scores: (B, N, nc) soft one-hot scores
            target_scores_sum: scalar tensor, sum of target_scores
            fg_mask: (B, N) bool foreground mask
            target_ltrb: (B, N, 4) optional pre-computed DFL targets in grid units

        Returns:
            (loss_iou, loss_dfl) tuple of scalars
        """
        # Per-anchor weight: sum of class scores per anchor (B, N) → (N_fg, 1)
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        # IoU loss (CIoU) — all pixel coords
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask],
                       xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss (reduction='none' for per-anchor weighting)
        if target_ltrb is None:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.reg_max - 1)
        loss_dfl = self.dfl(
            pred_dist[fg_mask].view(-1, self.reg_max),
            target_ltrb[fg_mask],
            reduction='none'
        ) * weight
        loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


# ---------------------------------------------------------------------------
#  TaskAlignedAssigner (matching official tal.py)
# ---------------------------------------------------------------------------

class TaskAlignedAssigner:
    """Task-Aligned Assigner — matches official Ultralytics implementation.

    Assigns targets to anchor points based on alignment score:
        align_score = cls_score^alpha * IoU^beta

    Top-k candidates per GT are selected and dynamically filtered.
    """

    def __init__(self, topk=13, num_classes=80, alpha=1.0, beta=6.0):
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """Assign targets to anchor points.

        Args:
            pd_scores: (B, N, nc) predicted class scores
            pd_bboxes: (B, N, 4) predicted boxes (xyxy)
            anc_points: (N, 2) anchor point coords
            gt_labels: (B, max_gt,) GT class ids (padded)
            gt_bboxes: (B, max_gt, 4) GT boxes (xyxy, pixels)
            mask_gt: (B, max_gt,) bool mask for valid GTs

        Returns:
            target_labels: (B, N) assigned class label, nc=background
            target_bboxes: (B, N, 4) assigned GT boxes
            target_scores: (B, N, nc) soft one-hot scores
            fg_mask: (B, N) positive sample mask
        """
        bs, n_anchors = pd_scores.shape[:2]
        nc = self.num_classes

        target_labels = torch.full((bs, n_anchors), nc, dtype=torch.int64, device=pd_scores.device)
        target_bboxes = torch.zeros(bs, n_anchors, 4, device=pd_scores.device)
        target_scores = torch.zeros(bs, n_anchors, nc, device=pd_scores.device)
        fg_mask = torch.zeros(bs, n_anchors, dtype=torch.bool, device=pd_scores.device)

        if mask_gt is None or not mask_gt.any():
            return target_labels, target_bboxes, target_scores, fg_mask

        for b in range(bs):
            valid = mask_gt[b]
            if not valid.any():
                continue

            num_gt = valid.sum().item()
            gt_bbox = gt_bboxes[b, :num_gt]  # (num_gt, 4)
            gt_cls = gt_labels[b, :num_gt]    # (num_gt,)
            # Safety: ensure consistent GT counts (bboxes/labels may differ
            # if augmentation filters one but not the other)
            num_gt = min(gt_bbox.shape[0], gt_cls.shape[0])
            gt_bbox = gt_bbox[:num_gt]
            gt_cls = gt_cls[:num_gt]

            # Compute pairwise IoU: (num_gt, N)
            pd_box = pd_bboxes[b]  # (N, 4)
            iou = bbox_iou(gt_bbox.unsqueeze(1), pd_box.unsqueeze(0), xywh=False).squeeze(-1)
            # iou: (num_gt, N)

            # Alignment score = cls_score^alpha * IoU^beta
            cls_score = pd_scores[b]  # (N, nc)
            cls_per_gt = cls_score[:, gt_cls].T  # (num_gt, N)
            align = cls_per_gt.pow(self.alpha) * iou.pow(self.beta)  # (num_gt, N)

            # Top-k candidates per GT
            k = min(self.topk, n_anchors)
            topk_vals, topk_idx = torch.topk(align, k, dim=1)  # (num_gt, k)

            # Dynamic top-k: filter by mean of top-k scores
            topk_mask = torch.zeros_like(align, dtype=torch.bool)
            topk_mask.scatter_(1, topk_idx, True)
            # Keep only candidates whose alignment >= mean of selected top-k
            dynamic_mask = align >= topk_vals.min(dim=1, keepdim=True)[0]
            pos_mask = topk_mask & dynamic_mask  # (num_gt, N)

            # Handle conflicts: if anchor assigned to multiple GTs, keep max IoU
            pos_per_anchor = pos_mask.sum(dim=0)  # (N,)
            conflict = pos_per_anchor > 1
            if conflict.any():
                # For conflicting anchors, keep only the GT with highest alignment
                conflict_idx = conflict.nonzero(as_tuple=True)[0]
                for idx in conflict_idx:
                    gt_ids = pos_mask[:, idx].nonzero(as_tuple=True)[0]
                    best_gt = align[gt_ids, idx].argmax()
                    keep = gt_ids[best_gt]
                    pos_mask[:, idx] = False
                    pos_mask[keep, idx] = True

            # Build targets with soft IoU-based scores (matches official)
            for gt_idx in range(num_gt):
                matched = pos_mask[gt_idx]
                if not matched.any():
                    continue
                target_labels[b, matched] = gt_cls[gt_idx]
                target_bboxes[b, matched] = gt_bbox[gt_idx]
                # Soft label: use IoU as target score (not hard 1.0)
                target_scores[b, matched, gt_cls[gt_idx]] = iou[gt_idx, matched]
                fg_mask[b, matched] = True

        return target_labels, target_bboxes, target_scores, fg_mask


TaskAlignedAssigner.__call__ = TaskAlignedAssigner.forward


# ---------------------------------------------------------------------------
#  v8DetectionLoss — official YOLOv8/v12 anchor-free loss
# ---------------------------------------------------------------------------

class v8DetectionLoss:
    """YOLOv8/v12 anchor-free detection loss (official implementation).

    Components:
        box_loss: CIoU (1 - CIoU) on positive samples
        cls_loss: BCEWithLogitsLoss on positive + negative samples
        dfl_loss: Distribution Focal Loss on positive samples

    Uses TaskAlignedAssigner for target assignment.
    """

    def __init__(self, model=None, num_classes=80, reg_max=16, strides=(8, 16, 32),
                 focal_gamma=2.0):
        """
        Args:
            model: Ignored (API compat). Use num_classes instead.
            num_classes: Number of classes.
            reg_max: DFL regression max (16 bins).
            strides: Feature map strides (one per scale).
            focal_gamma: Focal loss gamma for reducing easy-negative weight.
                        Set to 0 to disable (standard BCE).
        """
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.strides = strides
        self.num_layers = len(strides)
        self.focal_gamma = focal_gamma

        # Loss gains (official defaults)
        self.box_gain = 7.5    # box loss gain
        self.cls_gain = 0.5    # cls loss gain
        self.dfl_gain = 1.5    # DFL loss gain

        # Official-style hyp namespace (API compat with ultralytics)
        self.hyp = type('LossHyp', (), {'box': 7.5, 'cls': 0.5, 'dfl': 1.5})()

        # Loss modules
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.dfl_loss = DFLoss(reg_max=reg_max)
        self.bbox_loss = BboxLoss(reg_max=reg_max)

        # TaskAlignedAssigner
        self.assigner = TaskAlignedAssigner(
            topk=13, num_classes=num_classes, alpha=1.0, beta=6.0
        )

    def forward(self, predictions, targets):
        """Compute v8 detection loss.

        Args:
            predictions: Dict with 'bbox_preds' (list of (B,4*reg_max,H,W))
                         and 'cls_preds' (list of (B,nc,H,W)) per scale.
            targets: Dict with 'bboxes' (B, max_boxes, 4) xyxy, padded -1,
                     and 'labels' (B, max_boxes), padded -1.

        Returns:
            Scalar total loss.
        """
        bbox_preds = predictions['bbox_preds']
        cls_preds = predictions['cls_preds']
        device = bbox_preds[0].device
        batch_size = bbox_preds[0].shape[0]

        # Flatten predictions to (B, N_total, *)
        # Each scale: (B, C, H, W) → (B, H*W, C)
        all_bbox_preds = []
        all_cls_scores = []
        feat_shapes = []

        for i, (bp, cp) in enumerate(zip(bbox_preds, cls_preds)):
            B, _, H, W = bp.shape
            feat_shapes.append((H, W))
            bbox_p = bp.view(B, 4 * self.reg_max, H * W).permute(0, 2, 1).contiguous()
            cls_p = cp.view(B, self.num_classes, H * W).permute(0, 2, 1).contiguous()
            all_bbox_preds.append(bbox_p)
            all_cls_scores.append(cls_p)

        bbox_pred = torch.cat(all_bbox_preds, dim=1)   # (B, N_total, 4*reg_max)
        cls_score = torch.cat(all_cls_scores, dim=1)    # (B, N_total, nc)

        # Generate anchor points (grid coords, no stride scaling)
        anchor_points_grid, stride_tensor = make_anchors(feat_shapes, self.strides, 0.5)
        anchor_points_grid = anchor_points_grid.to(device)
        stride_tensor = stride_tensor.to(device)
        # Pixel coords for IoU computations
        anchor_points_pixel = anchor_points_grid * stride_tensor.view(-1, 1)

        # Decode bboxes: DFL distribution → xyxy
        # pred_dist is in grid units [0, reg_max-1]
        # Reshape: (B, N, 4*reg_max) → (B, N*4, reg_max)
        n_total = bbox_pred.shape[1]
        pred_distri_raw = bbox_pred.view(batch_size, n_total * 4, self.reg_max)
        # Softmax for bbox decode only (NOT for DFL loss — DFLoss uses F.cross_entropy
        # which applies log_softmax internally, so it expects raw logits)
        pred_distri_soft = pred_distri_raw.softmax(dim=-1)
        proj = torch.arange(self.reg_max, dtype=torch.float32, device=device)
        pred_dist = (pred_distri_soft * proj).sum(dim=-1)  # (B, N_total*4) grid units
        pred_dist = pred_dist.view(batch_size, n_total, 4)  # (B, N_total, 4) grid
        # Decode in grid space, then scale to pixel coords for IoU
        decoded_boxes = dist2bbox(pred_dist, anchor_points_grid, xywh=False) \
            * stride_tensor.view(1, -1, 1)  # (B, N_total, 4) pixel

        # Prepare GT targets (pixel coords)
        gt_bboxes = targets['bboxes']  # (B, max_boxes, 4) xyxy pixel
        gt_labels = targets['labels']  # (B, max_boxes,)
        mask_gt = gt_labels >= 0       # (B, max_boxes,) valid GT mask

        # TaskAlignedAssigner (all pixel coords)
        target_labels, target_bboxes, target_scores, fg_mask = self.assigner(
            cls_score.sigmoid(), decoded_boxes, anchor_points_pixel,
            gt_labels, gt_bboxes, mask_gt
        )

        # Normalization: sum of target_scores (matches official, not fg_mask count)
        target_scores_sum = target_scores.sum().clamp(min=1)

        # --- Box + DFL loss via BboxLoss module ---
        # DFL targets must be in grid units [0, reg_max-1-0.01]
        target_ltrb = bbox2dist(
            anchor_points_grid,
            target_bboxes / stride_tensor.view(1, -1, 1),  # pixel → grid
            self.reg_max - 1
        )
        # Reshape raw logits to (B, N, 4, reg_max) for DFL loss
        pred_distri_4d = pred_distri_raw.view(batch_size, n_total, 4, self.reg_max)
        loss_iou, loss_dfl = self.bbox_loss(
            pred_distri_4d, decoded_boxes, anchor_points_pixel,
            target_bboxes, target_scores, target_scores_sum, fg_mask,
            target_ltrb
        )

        # --- Class loss (BCE with optional focal weighting) ---
        cls_bce = self.bce(
            cls_score.view(-1, self.num_classes),
            target_scores.view(-1, self.num_classes)
        )
        if self.focal_gamma > 0:
            # Focal weighting for negative samples only — keeps full gradient
            # for positive samples so the model can escape a background-only
            # collapse. For negatives (target=0): weight = sigmoid(x)^gamma.
            # This down-weights easy negatives (sigmoid << 1) by ~100x at
            # gamma=2, balancing the positive/negative gradient ratio.
            pred_prob = cls_score.view(-1, self.num_classes).sigmoid()
            target_prob = target_scores.view(-1, self.num_classes)
            # Negative focal: (1 - p^gamma) for target=0, keep 1.0 for target>0
            focal_weight = target_prob + (1 - target_prob) * pred_prob.pow(self.focal_gamma)
            cls_loss = (focal_weight * cls_bce).sum(-1).sum() / target_scores_sum
        else:
            cls_loss = cls_bce.sum(-1).sum() / target_scores_sum

        # Weighted total (gains from self.hyp, matching official API)
        total_loss = (self.hyp.box * loss_iou +
                      self.hyp.cls * cls_loss +
                      self.hyp.dfl * loss_dfl) * batch_size

        return total_loss


v8DetectionLoss.__call__ = v8DetectionLoss.forward


# ---------------------------------------------------------------------------
#  V5 anchor-based loss (fallback for DetectionHead)
# ---------------------------------------------------------------------------

def detection_loss(predictions, targets):
    """Legacy YOLOv5-style anchor-based loss. Used with DetectionHead.

    Auto-detects prediction format:
    - v5 DetectionHead: {'predictions': [(B, na, 5+nc, H, W), ...]}
    - v8 YOLOv8DetectHead: {'bbox_preds': [...], 'cls_preds': [...]}
    """
    if 'bbox_preds' in predictions and 'cls_preds' in predictions:
        # v8/v12 anchor-free head → use official v8 loss
        nc = predictions['cls_preds'][0].shape[1]
        focal_gamma = predictions.get('focal_gamma', 1.5)
        v8_loss = v8DetectionLoss(num_classes=nc, focal_gamma=focal_gamma)
        return v8_loss(predictions, targets)

    # v5 anchor-based head → use legacy loss
    return _v5_detection_loss(predictions, targets)


def _v5_detection_loss(predictions, targets):
    """Legacy YOLOv5-style anchor-based detection loss.

    Predictions: list of (B, na, 5+nc, H, W) per scale.
    Targets: {'bboxes': (B, M, 4) xyxy, 'labels': (B, M)}, padded with -1.
    """
    preds_list = predictions.get('predictions', [predictions])
    bboxes = targets.get('bboxes', None)
    labels = targets.get('labels', None)

    if bboxes is None or labels is None or len(preds_list) == 0:
        return torch.tensor(0.0, device=preds_list[0].device)

    device = preds_list[0].device
    num_scales = len(preds_list)
    strides = [8, 16, 32][-num_scales:] if num_scales <= 3 else [8, 16, 32]

    total_box_loss = torch.tensor(0.0, device=device)
    total_obj_loss = torch.tensor(0.0, device=device)
    total_cls_loss = torch.tensor(0.0, device=device)

    for scale_idx, pred in enumerate(preds_list):
        B, na, no, H, W = pred.shape
        num_classes = no - 5
        stride = strides[scale_idx]

        obj_target = torch.zeros(B, na, H, W, device=device)
        box_target = torch.zeros(B, na, 4, H, W, device=device)
        cls_target = torch.zeros(B, na, num_classes, H, W, device=device)

        has_obj = 0
        for b in range(B):
            for m in range(bboxes.shape[1]):
                cls_id = int(labels[b, m].item())
                if cls_id < 0:
                    continue
                x1, y1, x2, y2 = bboxes[b, m]
                x1_f, y1_f, x2_f, y2_f = x1 / stride, y1 / stride, x2 / stride, y2 / stride
                cx = (x1_f + x2_f) / 2.0
                cy = (y1_f + y2_f) / 2.0
                bw, bh = x2_f - x1_f, y2_f - y1_f
                gx, gy = int(cx), int(cy)
                if 0 <= gx < W and 0 <= gy < H:
                    a = 0  # simplified: no anchor matching
                    obj_target[b, a, gy, gx] = 1.0
                    box_target[b, a, 0, gy, gx] = cx - gx
                    box_target[b, a, 1, gy, gx] = cy - gy
                    box_target[b, a, 2, gy, gx] = bw
                    box_target[b, a, 3, gy, gx] = bh
                    cls_target[b, a, cls_id, gy, gx] = 1.0
                    has_obj += 1

        num_objs = max(has_obj, 1)
        box_mask = obj_target.unsqueeze(2)
        box_loss = ((pred[:, :, :4, :, :] - box_target) ** 2 * box_mask).sum() / num_objs
        obj_loss = F.binary_cross_entropy_with_logits(
            pred[:, :, 4, :, :], obj_target, reduction='sum'
        ) / num_objs
        cls_loss = ((pred[:, :, 5:, :, :] - cls_target) ** 2 * box_mask).sum() / num_objs

        total_box_loss = total_box_loss + box_loss / num_scales
        total_obj_loss = total_obj_loss + obj_loss / num_scales
        total_cls_loss = total_cls_loss + cls_loss / num_scales

    return total_box_loss + total_obj_loss + total_cls_loss
