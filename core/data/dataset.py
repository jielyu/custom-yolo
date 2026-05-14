"""Dataset classes for detection tasks."""

import os
import random
from typing import Dict, Any, Optional, List, Tuple

import torch
import numpy as np
import cv2
from torch.utils.data import Dataset


class COCODataset(Dataset):
    """COCO dataset loader for YOLO-format labels.

    Expects dataset directory structure:
        {data_root}/
          images/{split}/
          labels/{split}/
          {split}.txt  (list of relative image paths, one per line)

    Label format per line: class_id cx cy w h  (normalized 0-1).
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train2017",
        image_size: Tuple[int, int] = (640, 640),
        num_classes: int = 80,
        transform: Optional[Any] = None,
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            data_root: Root path of the COCO dataset.
            split: Dataset split name (e.g., "train2017", "val2017").
            image_size: Target image size (H, W) for resizing.
            num_classes: Number of classes.
            transform: Augmentation pipeline to apply.
            max_samples: If set, limit dataset to this many samples.
        """
        self.data_root = data_root
        self.split = split
        self.image_size = image_size
        self.num_classes = num_classes
        self.transform = transform

        # Read image path list from {split}.txt
        list_file = os.path.join(data_root, f"{split}.txt")
        if not os.path.exists(list_file):
            raise FileNotFoundError(f"Image list file not found: {list_file}")

        with open(list_file, "r") as f:
            self.image_paths = [line.strip().lstrip("./").replace("\\", "/") for line in f if line.strip()]

        if max_samples is not None:
            self.image_paths = self.image_paths[:max_samples]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rel_path = self.image_paths[idx]
        img_path = os.path.join(self.data_root, rel_path)
        # Label: replace "images" with "labels" and ".jpg" with ".txt"
        label_rel = rel_path.replace("images", "labels").replace(".jpg", ".txt").replace(".png", ".txt")
        label_path = os.path.join(self.data_root, label_rel)

        # Load image as BGR numpy for augmentation pipeline
        try:
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError
        except Exception:
            return {
                "image": np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8),
                "bboxes": np.zeros((0, 4), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
            }

        # Load labels (YOLO format: class_id cx cy w h, normalized)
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

        data = {
            "image": img,  # (H, W, 3) uint8 BGR
            "bboxes": np.array(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), dtype=np.float32),
            "labels": np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64),
        }

        if self.transform:
            data = self.transform(data)

        return data


class DetectionDataset(Dataset):
    """Detection dataset that loads images and annotations.

    If no annotation file is provided, generates synthetic data with random images and boxes.
    """

    def __init__(
        self,
        num_samples: int = 100,
        image_size: Tuple[int, int] = (640, 640),
        num_classes: int = 10,
        num_channels: int = 3,
        annotation_file: Optional[str] = None,
        transform: Optional[Any] = None,
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.annotation_file = annotation_file
        self.transform = transform
        self.synthetic = annotation_file is None

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.synthetic:
            return self._generate_synthetic()
        else:
            return self._load_real(idx)

    def _generate_synthetic(self) -> Dict[str, torch.Tensor]:
        """Generate synthetic data: random image and random bounding boxes."""
        H, W = self.image_size
        C = self.num_channels

        # Random image
        image = torch.rand(C, H, W, dtype=torch.float32)

        # Random number of boxes (1-5)
        num_boxes = random.randint(1, 5)
        bboxes = torch.zeros(num_boxes, 4)
        labels = torch.zeros(num_boxes, dtype=torch.long)

        for i in range(num_boxes):
            # Generate random box coordinates in xyxy format
            x1 = random.uniform(0, W * 0.7)
            y1 = random.uniform(0, H * 0.7)
            w = random.uniform(20, W * 0.3)
            h = random.uniform(20, H * 0.3)
            bboxes[i] = torch.tensor([x1, y1, min(x1 + w, W), min(y1 + h, H)])
            labels[i] = random.randint(0, self.num_classes - 1)

        data = {"image": image, "bboxes": bboxes, "labels": labels}

        if self.transform:
            data = self.transform(data)

        return data

    def _load_real(self, idx: int) -> Dict[str, torch.Tensor]:
        """Load real data from disk. Placeholder for future implementation."""
        raise NotImplementedError("Loading real data not yet implemented")


class DualImageDataset(Dataset):
    """Dataset that produces paired images (RGB + NIR) for dual-image input."""

    def __init__(
        self,
        num_samples: int = 100,
        image_size: Tuple[int, int] = (640, 640),
        num_classes: int = 10,
        transform: Optional[Any] = None,
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        H, W = self.image_size

        # Generate synthetic RGB and NIR images
        image_rgb = torch.rand(3, H, W, dtype=torch.float32)
        image_nir = torch.rand(3, H, W, dtype=torch.float32)

        # Random boxes
        num_boxes = random.randint(1, 5)
        bboxes = torch.zeros(num_boxes, 4)
        labels = torch.zeros(num_boxes, dtype=torch.long)

        for i in range(num_boxes):
            x1 = random.uniform(0, W * 0.7)
            y1 = random.uniform(0, H * 0.7)
            w = random.uniform(20, W * 0.3)
            h = random.uniform(20, H * 0.3)
            bboxes[i] = torch.tensor([x1, y1, min(x1 + w, W), min(y1 + h, H)])
            labels[i] = random.randint(0, self.num_classes - 1)

        data = {
            "image_rgb": image_rgb,
            "image_nir": image_nir,
            "bboxes": bboxes,
            "labels": labels,
        }

        if self.transform:
            data = self.transform(data)

        return data
