"""Dataset classes for detection tasks."""

import random
from typing import Dict, Any, Optional, List, Tuple

import torch
import numpy as np
from torch.utils.data import Dataset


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
