"""Data augmentation module with base classes and concrete implementations."""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Tuple

import torch
import torch.nn.functional as F
import numpy as np
import cv2


class BaseAugmentation(ABC):
    """Abstract base class for all augmentations.

    All custom augmentations must inherit from this class and implement `__call__`.
    """

    @abstractmethod
    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply augmentation to the data dictionary.

        Args:
            data: Dictionary containing at minimum {"image": Tensor(C,H,W), "bboxes": Tensor(N,4), "labels": Tensor(N,)}.

        Returns:
            Augmented data dictionary with the same structure.
        """
        pass


class AugmentationPipeline:
    """Sequential augmentation pipeline that applies a chain of augmentations."""

    def __init__(self, augmentations: List[BaseAugmentation]):
        self.augmentations = augmentations

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        for aug in self.augmentations:
            data = aug(data)
        return data

    def __repr__(self) -> str:
        return f"AugmentationPipeline({self.augmentations})"


class ResizeAug(BaseAugmentation):
    """Resize augmentation that resizes images to a target size."""

    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        self.target_size = target_size

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]  # (C, H, W)
        if isinstance(image, torch.Tensor):
            image = F.interpolate(
                image.unsqueeze(0), size=self.target_size, mode="bilinear", align_corners=False
            ).squeeze(0)
        else:
            image = cv2.resize(image, self.target_size)
        data["image"] = image
        return data


class NormalizeAug(BaseAugmentation):
    """Normalize image tensor with mean and std."""

    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]
        if isinstance(image, torch.Tensor):
            # Adapt mean/std to the image channels
            C = image.shape[0]
            if C != 3:
                mean = self.mean.repeat((C // 3 + 1, 1, 1))[:C]
                std = self.std.repeat((C // 3 + 1, 1, 1))[:C]
            else:
                mean, std = self.mean, self.std
            data["image"] = (image - mean) / std
        else:
            # HWC numpy array: reshape mean/std to (1, 1, 3) for broadcasting
            mean = np.array(self.mean).reshape(-1)
            std = np.array(self.std).reshape(-1)
            data["image"] = (image - mean) / std
        return data


class ImagePairConcat(BaseAugmentation):
    """Concatenate two images along the channel dimension.

    Expects data dict to have 'image_rgb' and 'image_nir' keys.
    Produces a single 'image' tensor with shape (6, H, W).
    """

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        rgb = data.get("image_rgb")
        nir = data.get("image_nir")
        if rgb is None or nir is None:
            raise KeyError("ImagePairConcat requires 'image_rgb' and 'image_nir' in data dict")

        # Convert to tensors if needed
        if not isinstance(rgb, torch.Tensor):
            rgb = torch.from_numpy(rgb).float()
        if not isinstance(nir, torch.Tensor):
            nir = torch.from_numpy(nir).float()

        # Ensure channel-first format (C, H, W)
        if rgb.dim() == 3 and rgb.shape[-1] in (1, 3, 4):
            rgb = rgb.permute(2, 0, 1)
        if nir.dim() == 3 and nir.shape[-1] in (1, 3, 4):
            nir = nir.permute(2, 0, 1)

        # Normalize to [0, 1] if needed
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        if nir.max() > 1.0:
            nir = nir / 255.0

        # Concatenate along channel dimension
        data["image"] = torch.cat([rgb, nir], dim=0)  # (6, H, W)
        return data


class ChannelReducer(BaseAugmentation):
    """Reduce image channels to a target number (e.g., grayscale conversion)."""

    def __init__(self, target: int = 1, method: str = "mean"):
        self.target = target
        self.method = method

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float()

        C = image.shape[0]
        if C == self.target:
            return data

        if self.method == "mean":
            # Group channels and take mean
            groups = C // self.target
            image = image.view(self.target, groups, *image.shape[1:]).mean(dim=1)
        elif self.method == "first":
            image = image[:self.target]
        elif self.method == "sum":
            groups = C // self.target
            image = image.view(self.target, groups, *image.shape[1:]).sum(dim=1)

        data["image"] = image
        return data


class MosaicAugmentation(BaseAugmentation):
    """Mosaic augmentation that combines 4 images into one."""

    def __init__(self, output_size: Tuple[int, int] = (640, 640)):
        self.output_size = output_size

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # In a real implementation, this would combine 4 images.
        # For now, we assume the dataset provides 4 images in the dict.
        images = data.get("mosaic_images", [data["image"]] * 4)

        h, w = self.output_size
        mosaic = torch.zeros((images[0].shape[0], h, w), dtype=torch.float32)

        # Place images at 4 corners
        cx, cy = w // 2, h // 2
        placements = [
            (slice(0, cy), slice(0, cx)),
            (slice(0, cy), slice(cx, w)),
            (slice(cy, h), slice(0, cx)),
            (slice(cy, h), slice(cx, w)),
        ]

        for img, (rows, cols) in zip(images, placements):
            if isinstance(img, torch.Tensor):
                resized = F.interpolate(
                    img.unsqueeze(0), size=(rows.stop - rows.start, cols.stop - cols.start),
                    mode="bilinear", align_corners=False
                ).squeeze(0)
                mosaic[:, rows, cols] = resized

        data["image"] = mosaic
        return data


# ============================================================================
#  Ultralytics-compatible augmentations (numpy-based, BGR images)
# ============================================================================


class RandomHSV(BaseAugmentation):
    """HSV jitter augmentation matching official ultralytics implementation.

    Defaults: hgain=0.015, sgain=0.7, vgain=0.4 (YOLO detection training).
    """

    def __init__(self, hgain: float = 0.015, sgain: float = 0.7, vgain: float = 0.4):
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        img = data["image"]
        if not isinstance(img, np.ndarray) or img.shape[2] != 3:
            return data
        if self.hgain == 0 and self.sgain == 0 and self.vgain == 0:
            return data

        r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1
        hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))

        dtype = img.dtype
        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)
        lut_sat[0] = 0  # prevent pure white from changing hue

        img_hsv = cv2.merge((
            cv2.LUT(hue, lut_hue),
            cv2.LUT(sat, lut_sat),
            cv2.LUT(val, lut_val),
        ))
        data["image"] = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)
        return data


class RandomFlip(BaseAugmentation):
    """Random horizontal/vertical flip matching official ultralytics implementation.

    Defaults: p=0.5, direction="horizontal".
    Transforms bbox coordinates accordingly.
    """

    def __init__(self, p: float = 0.5, direction: str = "horizontal"):
        assert direction in ("horizontal", "vertical")
        self.p = p
        self.direction = direction

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        img = data["image"]
        bboxes = data.get("bboxes")

        if not isinstance(img, np.ndarray):
            return data

        h, w = img.shape[:2]

        if self.direction == "horizontal" and np.random.random() < self.p:
            data["image"] = np.ascontiguousarray(img[:, ::-1, :])
            if bboxes is not None and len(bboxes) > 0:
                x1 = bboxes[:, 0].copy()
                x2 = bboxes[:, 2].copy()
                bboxes[:, 0] = w - x2
                bboxes[:, 2] = w - x1

        if self.direction == "vertical" and np.random.random() < self.p:
            data["image"] = np.ascontiguousarray(img[::-1, :, :])
            if bboxes is not None and len(bboxes) > 0:
                y1 = bboxes[:, 1].copy()
                y2 = bboxes[:, 3].copy()
                bboxes[:, 1] = h - y2
                bboxes[:, 3] = h - y1

        return data


class RandomPerspective(BaseAugmentation):
    """Random perspective/affine transform matching official ultralytics implementation.

    Applies combined: scale + translate + rotation + shear + perspective.
    Transforms both image and bounding boxes.

    Defaults: degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0.
    """

    def __init__(
        self,
        degrees: float = 0.0,
        translate: float = 0.1,
        scale: float = 0.5,
        shear: float = 0.0,
        perspective: float = 0.0,
        border: Tuple[int, int] = (0, 0),
    ):
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.shear = shear
        self.perspective = perspective
        self.border = border

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        img = data["image"]
        if not isinstance(img, np.ndarray):
            return data
        if self.scale <= 0 and self.translate <= 0 and self.degrees <= 0 and self.shear <= 0:
            return data

        h, w = img.shape[:2]
        border_x, border_y = self.border

        # Build transformation matrix: T @ S @ R @ P @ C
        # C: center (translate to origin)
        C = np.eye(3, dtype=np.float32)
        C[0, 2] = -w / 2
        C[1, 2] = -h / 2

        # P: perspective
        P = np.eye(3, dtype=np.float32)
        P[2, 0] = np.random.uniform(-self.perspective, self.perspective)
        P[2, 1] = np.random.uniform(-self.perspective, self.perspective)

        # R: rotation + scale
        angle = np.random.uniform(-self.degrees, self.degrees)
        s = np.random.uniform(1 - self.scale, 1 + self.scale)
        R = np.eye(3, dtype=np.float32)
        if angle != 0 or s != 1:
            R[:2] = cv2.getRotationMatrix2D((0, 0), angle, s)

        # S: shear
        S = np.eye(3, dtype=np.float32)
        if self.shear > 0:
            S[0, 1] = np.tan(np.random.uniform(-self.shear, self.shear) * np.pi / 180)
            S[1, 0] = np.tan(np.random.uniform(-self.shear, self.shear) * np.pi / 180)

        # T: translation
        T = np.eye(3, dtype=np.float32)
        T[0, 2] = np.random.uniform(0.5 - self.translate, 0.5 + self.translate) * (w + border_x * 2)
        T[1, 2] = np.random.uniform(0.5 - self.translate, 0.5 + self.translate) * (h + border_y * 2)

        M = T @ S @ R @ P @ C

        # Determine output size
        out_w = w + border_x * 2
        out_h = h + border_y * 2

        # Apply transform
        if self.perspective > 0 or self.shear > 0 or self.degrees > 0:
            img_out = cv2.warpPerspective(img, M, dsize=(out_w, out_h), borderValue=(114, 114, 114))
        else:
            img_out = cv2.warpAffine(img, M[:2], dsize=(out_w, out_h), borderValue=(114, 114, 114))

        data["image"] = img_out

        # Transform bboxes (and sync labels if boxes are filtered out)
        bboxes = data.get("bboxes")
        if bboxes is not None and len(bboxes) > 0:
            labels = data.get("labels")
            data["bboxes"], data["labels"] = self._apply_bboxes(bboxes, M, labels)

        return data

    def _apply_bboxes(self, bboxes: np.ndarray, M: np.ndarray,
                      labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform bounding boxes through the perspective/affine matrix.

        Filters invalid boxes (area <= 2) and syncs labels accordingly.
        """
        n = len(bboxes)
        if n == 0:
            return bboxes, labels

        # Convert xyxy to 4-corner points: (N, 4, 2) → (N*4, 2)
        xy = np.zeros((n * 4, 3), dtype=np.float32)
        xy[:, 0] = np.tile(bboxes[:, [0, 2, 2, 0]].reshape(-1), 1).ravel()
        xy[:, 1] = np.tile(bboxes[:, [1, 1, 3, 3]].reshape(-1), 1).ravel()
        xy[:, 2] = 1

        # Apply transformation
        xy = xy @ M.T  # (N*4, 3)

        # Perspective division if needed
        if (np.abs(xy[:, 2]) > 1e-6).any():
            xy[:, :2] /= xy[:, 2:3]

        xy = xy[:, :2].reshape(n, 8)
        # New xyxy from min/max of four corners
        x = xy[:, [0, 2, 4, 6]]
        y = xy[:, [1, 3, 5, 7]]
        new_boxes = np.stack([
            x.min(axis=1),
            y.min(axis=1),
            x.max(axis=1),
            y.max(axis=1),
        ], axis=1).astype(np.float32)

        # Filter valid boxes (area > 0, reasonable shape)
        w_box = new_boxes[:, 2] - new_boxes[:, 0]
        h_box = new_boxes[:, 3] - new_boxes[:, 1]
        valid = (w_box > 2) & (h_box > 2)
        if not valid.all():
            new_boxes = new_boxes[valid]
            if labels is not None and len(labels) == n:
                labels = labels[valid]
        return new_boxes, labels


class LetterBox(BaseAugmentation):
    """Resize + padding matching official ultralytics LetterBox implementation.

    Resizes image keeping aspect ratio, then pads to target size.
    Defaults: new_shape=(640, 640), auto=False, scaleup=True, stride=32.
    """

    def __init__(
        self,
        new_shape: Tuple[int, int] = (640, 640),
        auto: bool = False,
        scaleup: bool = True,
        stride: int = 32,
    ):
        self.new_shape = new_shape
        self.auto = auto
        self.scaleup = scaleup
        self.stride = stride

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        img = data["image"]
        if not isinstance(img, np.ndarray):
            return data

        h, w = img.shape[:2]
        new_h, new_w = self.new_shape

        # Compute scale and padding
        r = min(new_h / h, new_w / w)
        if not self.scaleup:
            r = min(r, 1.0)

        new_unpad_w, new_unpad_h = round(w * r), round(h * r)
        dw = new_w - new_unpad_w
        dh = new_h - new_unpad_h

        if self.auto:
            dw = dw % self.stride
            dh = dh % self.stride

        # Center padding
        dw /= 2
        dh /= 2

        # Resize if needed
        if (w, h) != (new_unpad_w, new_unpad_h):
            img = cv2.resize(img, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

        # Pad
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        data["image"] = img

        # Adjust bboxes
        bboxes = data.get("bboxes")
        if bboxes is not None and len(bboxes) > 0:
            bboxes = bboxes.copy()
            bboxes[:, [0, 2]] = bboxes[:, [0, 2]] * r + left
            bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * r + top
            data["bboxes"] = bboxes

        return data


def _load_raw_coco_sample(dataset, idx: int) -> Dict[str, Any]:
    """Load a raw COCO sample without applying augmentation transforms.

    Used by Mosaic and MixUp to sample other images without recursion.
    """
    if hasattr(dataset, '_get_raw_item'):
        return dataset._get_raw_item(idx)
    rel_path = dataset.image_paths[idx]
    img_path = os.path.join(dataset.data_root, rel_path)
    img = cv2.imread(img_path)
    if img is None:
        return {
            "image": np.zeros((640, 640, 3), dtype=np.uint8),
            "bboxes": np.zeros((0, 4), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int64),
        }
    label_rel = rel_path.replace("images", "labels").replace(".jpg", ".txt").replace(".png", ".txt")
    label_path = os.path.join(dataset.data_root, label_rel)
    bboxes = []
    labels = []
    img_h, img_w = img.shape[:2]
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                x1 = (cx - w / 2) * img_w
                y1 = (cy - h / 2) * img_h
                x2 = (cx + w / 2) * img_w
                y2 = (cy + h / 2) * img_h
                bboxes.append([x1, y1, x2, y2])
                labels.append(cls_id)
    return {
        "image": img,
        "bboxes": np.array(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), dtype=np.float32),
        "labels": np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64),
    }


class Mosaic(BaseAugmentation):
    """Mosaic augmentation combining 4 images into one.

    Matches official ultralytics Mosaic v4 implementation.
    Requires dataset reference to fetch other images.

    Args:
        dataset: PyTorch Dataset to sample other images from.
        imgsz: Base image size (default 640).
        p: Probability of applying mosaic (default 1.0).
    """

    def __init__(self, dataset=None, imgsz: int = 640, p: float = 1.0):
        self.dataset = dataset
        self.imgsz = imgsz
        self.p = p

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if np.random.random() > self.p or self.dataset is None:
            return data

        try:
            indices = [np.random.randint(0, len(self.dataset)) for _ in range(3)]
            mosaic_data = [_load_raw_coco_sample(self.dataset, idx) for idx in indices]
        except Exception:
            return data

        return self._mosaic4(data, mosaic_data)

    def _mosaic4(
        self, data: Dict[str, Any], others: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Create a 2x2 mosaic of 4 images."""
        s = self.imgsz
        canvas_h, canvas_w = s * 2, s * 2

        img4 = np.full((canvas_h, canvas_w, 3), 114, dtype=np.uint8)
        all_bboxes = []
        all_labels = []

        # Random mosaic center point
        xc = int(np.random.uniform(s * 0.5, s * 1.5))
        yc = int(np.random.uniform(s * 0.5, s * 1.5))

        # Consolidate all 4 images/labels
        images = [data] + list(others)

        for i, sample in enumerate(images):
            img = sample["image"]
            bboxes = sample.get("bboxes", np.zeros((0, 4), dtype=np.float32))
            labels = sample.get("labels", np.zeros((0,), dtype=np.int64))

            if not isinstance(img, np.ndarray):
                continue

            h, w = img.shape[:2]
            if h == 0 or w == 0:
                continue

            # Determine placement quadrant
            if i == 0:  # top-left
                x1a, y1a = max(xc - w, 0), max(yc - h, 0)
                x2a, y2a = xc, yc
                x1b, y1b = w - (x2a - x1a), h - (y2a - y1a)
                x2b, y2b = w, h
            elif i == 1:  # top-right
                x1a, y1a = xc, max(yc - h, 0)
                x2a, y2a = min(xc + w, canvas_w), yc
                x1b, y1b = 0, h - (y2a - y1a)
                x2b, y2b = min(w, x2a - x1a), h
            elif i == 2:  # bottom-left
                x1a, y1a = max(xc - w, 0), yc
                x2a, y2a = xc, min(yc + h, canvas_h)
                x1b, y1b = w - (x2a - x1a), 0
                x2b, y2b = w, min(h, y2a - y1a)
            else:  # bottom-right
                x1a, y1a = xc, yc
                x2a, y2a = min(xc + w, canvas_w), min(yc + h, canvas_h)
                x1b, y1b = 0, 0
                x2b, y2b = min(w, x2a - x1a), min(h, y2a - y1a)

            # Copy pixels
            padw = x1a - x1b
            padh = y1a - y1b
            img4[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]

            # Adjust bboxes
            if len(bboxes) > 0:
                bboxes = bboxes.copy()
                bboxes[:, [0, 2]] = bboxes[:, [0, 2]] - x1b + x1a
                bboxes[:, [1, 3]] = bboxes[:, [1, 3]] - y1b + y1a
                all_bboxes.append(bboxes)
                all_labels.append(labels)

        if all_bboxes:
            all_bboxes = np.concatenate(all_bboxes, axis=0)
            all_labels = np.concatenate(all_labels, axis=0)
            # Clip to canvas and remove zero-area boxes
            all_bboxes[:, [0, 2]] = np.clip(all_bboxes[:, [0, 2]], 0, canvas_w)
            all_bboxes[:, [1, 3]] = np.clip(all_bboxes[:, [1, 3]], 0, canvas_h)
            w_box = all_bboxes[:, 2] - all_bboxes[:, 0]
            h_box = all_bboxes[:, 3] - all_bboxes[:, 1]
            valid = (w_box > 2) & (h_box > 2)
            if valid.sum() > 0:
                all_bboxes = all_bboxes[valid]
                all_labels = all_labels[valid]
            else:
                all_bboxes = np.zeros((0, 4), dtype=np.float32)
                all_labels = np.zeros((0,), dtype=np.int64)
        else:
            all_bboxes = np.zeros((0, 4), dtype=np.float32)
            all_labels = np.zeros((0,), dtype=np.int64)

        return {
            "image": img4,
            "bboxes": all_bboxes,
            "labels": all_labels,
        }


class MixUp(BaseAugmentation):
    """MixUp augmentation blending two images.

    Matches official ultralytics MixUp implementation.
    Defaults: p=0.0 (disabled).

    Args:
        dataset: PyTorch Dataset to sample other images from.
        p: Probability of applying mixup.
    """

    def __init__(self, dataset=None, p: float = 0.0):
        self.dataset = dataset
        self.p = p

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if np.random.random() > self.p or self.dataset is None:
            return data

        try:
            idx = np.random.randint(0, len(self.dataset))
            other = _load_raw_coco_sample(self.dataset, idx)
        except Exception:
            return data

        img1 = data["image"]
        img2 = other["image"]

        if not isinstance(img1, np.ndarray) or not isinstance(img2, np.ndarray):
            return data

        # Remember original img2 size for bbox scaling
        img2_orig_h, img2_orig_w = img2.shape[:2]

        # Resize img2 to match img1
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_LINEAR)

        # Beta distribution blend
        r = np.random.beta(32.0, 32.0)
        data["image"] = (img1 * r + img2 * (1 - r)).astype(np.uint8)

        # Concatenate labels
        bboxes1 = data.get("bboxes", np.zeros((0, 4), dtype=np.float32))
        labels1 = data.get("labels", np.zeros((0,), dtype=np.int64))
        bboxes2 = other.get("bboxes", np.zeros((0, 4), dtype=np.float32))
        labels2 = other.get("labels", np.zeros((0,), dtype=np.int64))

        if len(bboxes2) > 0:
            if (img1.shape[0], img1.shape[1]) != (img2_orig_h, img2_orig_w):
                scale_x = img1.shape[1] / img2_orig_w
                scale_y = img1.shape[0] / img2_orig_h
                bboxes2 = bboxes2.copy()
                bboxes2[:, [0, 2]] *= scale_x
                bboxes2[:, [1, 3]] *= scale_y

            data["bboxes"] = np.concatenate([bboxes1, bboxes2], axis=0) if len(bboxes1) > 0 else bboxes2
            data["labels"] = np.concatenate([labels1, labels2], axis=0) if len(labels1) > 0 else labels2

        return data


class Format(BaseAugmentation):
    """Format augmentation converting numpy to tensor, normalizing.

    Matches official ultralytics Format step (final step in pipeline).

    Defaults: normalize=True, bbox_format="xywh", mean=0.0, std=1.0.
    """

    def __init__(
        self,
        normalize: bool = True,
        bbox_format: str = "xywh",
        mean: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        std: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        bgr_to_rgb: bool = True,
    ):
        self.normalize = normalize
        self.bbox_format = bbox_format
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.bgr_to_rgb = bgr_to_rgb

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        img = data["image"]

        if isinstance(img, np.ndarray):
            # Convert to float [0, 1]
            img = img.astype(np.float32) / 255.0

            # BGR → RGB if needed
            if self.bgr_to_rgb and img.shape[2] == 3:
                img = img[:, :, ::-1]

            # Normalize
            if self.normalize:
                img = (img - self.mean) / np.maximum(self.std, 1e-6)

            # HWC → CHW
            img = np.ascontiguousarray(img.transpose(2, 0, 1))
            data["image"] = torch.from_numpy(img).float()
        elif isinstance(img, torch.Tensor):
            pass  # Already a tensor, skip conversion
        else:
            data["image"] = torch.from_numpy(np.array(img)).float()

        # Convert bboxes to tensor and format
        bboxes = data.get("bboxes")
        if bboxes is not None and len(bboxes) > 0:
            if isinstance(bboxes, np.ndarray):
                if self.bbox_format == "xywh" and bboxes.shape[1] >= 4:
                    # xyxy → xywh: [x1, y1, x2, y2] → [x, y, w, h]
                    bboxes = bboxes.copy()
                    w_box = bboxes[:, 2] - bboxes[:, 0]
                    h_box = bboxes[:, 3] - bboxes[:, 1]
                    bboxes[:, 2] = w_box
                    bboxes[:, 3] = h_box
                data["bboxes"] = torch.from_numpy(bboxes).float()
            elif not isinstance(bboxes, torch.Tensor):
                data["bboxes"] = torch.from_numpy(np.array(bboxes)).float()
        else:
            data["bboxes"] = torch.zeros(0, 4, dtype=torch.float32)

        labels = data.get("labels")
        if labels is not None and len(labels) > 0:
            if isinstance(labels, np.ndarray):
                data["labels"] = torch.from_numpy(labels).long()
            elif not isinstance(labels, torch.Tensor):
                data["labels"] = torch.from_numpy(np.array(labels)).long()
        else:
            data["labels"] = torch.zeros(0, dtype=torch.long)

        return data


class AlbumentationsWrapper(BaseAugmentation):
    """Optional Albumentations transforms (blur, CLAHE, etc.).

    Default transforms: Blur(p=0.01), MedianBlur(p=0.01), ToGray(p=0.01), CLAHE(p=0.01).
    """

    def __init__(self, p: float = 1.0):
        self.p = p
        self._transform = None

    def _get_transform(self):
        if self._transform is not None:
            return self._transform
        try:
            import albumentations as A
            self._transform = A.Compose([
                A.Blur(p=0.01),
                A.MedianBlur(p=0.01),
                A.ToGray(p=0.01),
                A.CLAHE(p=0.01),
            ])
        except ImportError:
            self._transform = False
        return self._transform

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        img = data["image"]
        if not isinstance(img, np.ndarray) or img.shape[2] != 3:
            return data
        if np.random.random() > self.p:
            return data

        transform = self._get_transform()
        if transform is False:
            return data

        try:
            data["image"] = transform(image=img)["image"]
        except Exception:
            pass
        return data


def build_augmentation_pipeline(
    config: Optional[Dict] = None,
    dataset=None,
) -> AugmentationPipeline:
    """Build an augmentation pipeline from a configuration dictionary.

    Args:
        config: Dict with keys 'augmentations' containing a list of {type, params} dicts.
                If None, returns a default pipeline with ResizeAug and NormalizeAug.

    Returns:
        AugmentationPipeline instance.
    """
    if config is None:
        return AugmentationPipeline([
            ResizeAug((640, 640)),
            NormalizeAug(),
        ])

    aug_map = {
        # Original augmentations (tensor-based, backward compat)
        "ResizeAug": ResizeAug,
        "NormalizeAug": NormalizeAug,
        "ImagePairConcat": ImagePairConcat,
        "ChannelReducer": ChannelReducer,
        "MosaicAugmentation": MosaicAugmentation,
        # Ultralytics-compatible augmentations (numpy-based)
        "Mosaic": Mosaic,
        "MixUp": MixUp,
        "RandomPerspective": RandomPerspective,
        "RandomHSV": RandomHSV,
        "RandomFlip": RandomFlip,
        "LetterBox": LetterBox,
        "Format": Format,
        "Albumentations": AlbumentationsWrapper,
    }

    augmentations = []
    for aug_config in config.get("augmentations", []):
        aug_type = aug_config["type"]
        aug_params = aug_config.get("params", {}).copy()

        # Mosaic and MixUp need dataset reference
        if aug_type in ("Mosaic", "MixUp") and dataset is not None:
            aug_params.setdefault("dataset", dataset)

        if aug_type not in aug_map:
            raise ValueError(f"Unknown augmentation type: {aug_type}")
        augmentations.append(aug_map[aug_type](**aug_params))

    return AugmentationPipeline(augmentations)
