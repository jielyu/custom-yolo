"""Data augmentation module with base classes and concrete implementations."""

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
            data["image"] = (image - np.array(self.mean)) / np.array(self.std)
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


def build_augmentation_pipeline(config: Optional[Dict] = None) -> AugmentationPipeline:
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
        "ResizeAug": ResizeAug,
        "NormalizeAug": NormalizeAug,
        "ImagePairConcat": ImagePairConcat,
        "ChannelReducer": ChannelReducer,
        "MosaicAugmentation": MosaicAugmentation,
    }

    augmentations = []
    for aug_config in config.get("augmentations", []):
        aug_type = aug_config["type"]
        aug_params = aug_config.get("params", {})
        if aug_type not in aug_map:
            raise ValueError(f"Unknown augmentation type: {aug_type}")
        augmentations.append(aug_map[aug_type](**aug_params))

    return AugmentationPipeline(augmentations)
