"""DataLoader factory functions."""

from typing import Optional, Dict, Any, Tuple

import numpy as np
from torch.utils.data import DataLoader

from core.data.dataset import DetectionDataset, DualImageDataset, COCODataset
from core.data.augmentations import (
    AugmentationPipeline,
    build_augmentation_pipeline,
    LetterBox,
    Format,
)


def create_dataloader(
    dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 0,
    collate_fn=None,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a DataLoader from a dataset.

    Args:
        dataset: PyTorch Dataset instance.
        batch_size: Batch size.
        shuffle: Whether to shuffle the data.
        num_workers: Number of worker processes.
        collate_fn: Custom collate function. If None, uses default_dict_collate.
        pin_memory: Whether to pin memory for faster GPU transfer.

    Returns:
        DataLoader instance.
    """
    if collate_fn is None:
        collate_fn = default_dict_collate

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def default_dict_collate(batch):
    """Default collate function for dict-based datasets.

    Handles both torch.Tensor and numpy.ndarray values.
    Pads bboxes and labels with -1 to uniform length.
    """
    import torch

    if not batch:
        return {}

    keys = batch[0].keys()
    collated = {}
    for key in keys:
        values = [item[key] for item in batch]

        # Convert numpy arrays to tensors
        if isinstance(values[0], np.ndarray):
            values = [torch.from_numpy(v) for v in values]

        if isinstance(values[0], torch.Tensor):
            if key in ("bboxes", "labels"):
                max_len = max(v.shape[0] for v in values)
                padded = []
                for v in values:
                    if v.shape[0] < max_len:
                        pad_value = -1 if key == "labels" or v.dtype == torch.long else -1.0
                        pad = torch.full(
                            (max_len - v.shape[0], *v.shape[1:]),
                            pad_value,
                            dtype=v.dtype,
                        )
                        v = torch.cat([v, pad], dim=0)
                    padded.append(v)
                collated[key] = torch.stack(padded, dim=0)
            else:
                collated[key] = torch.stack(values, dim=0)
        else:
            collated[key] = values
    return collated


def build_dataloaders_from_config(
    config: Dict[str, Any],
    augmentation_pipeline: Optional[AugmentationPipeline] = None,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build train and validation dataloaders from configuration.

    Args:
        config: Configuration dict with 'data' section.
        augmentation_pipeline: Optional augmentation pipeline. If None, builds from config.

    Returns:
        Tuple of (train_loader, val_loader). val_loader may be None.
    """
    data_config = config.get("data", {})
    training_config = config.get("training", {})
    batch_size = data_config.get("batch_size", 16)
    num_workers = data_config.get("num_workers", 0)
    image_size = tuple(data_config.get("image_size", [640, 640]))
    use_pin_memory = training_config.get("device", "cpu") != "cpu"
    num_classes = data_config.get("num_classes", 10)
    num_channels = data_config.get("num_channels", 3)
    use_dual_image = data_config.get("use_dual_image", False)
    dataset_type = data_config.get("dataset_type", "synthetic")

    if augmentation_pipeline is None:
        augmentation_pipeline = build_augmentation_pipeline(
            data_config.get("augmentation", None)
        )

    # Create training dataset
    if dataset_type == "coco":
        data_root = data_config.get("data_root", ".")
        train_split = data_config.get("train_split", "train2017")
        train_max = data_config.get("train_samples", None)
        if train_max == 0:
            train_max = None
        # Build train pipeline with dataset reference for Mosaic
        train_pipeline = build_augmentation_pipeline(
            data_config.get("augmentation", None)
        )
        train_dataset = COCODataset(
            data_root=data_root,
            split=train_split,
            image_size=image_size,
            num_classes=num_classes,
            transform=train_pipeline,
            max_samples=train_max,
        )
        # Inject dataset reference into Mosaic/MixUp after dataset creation
        if train_pipeline is not None:
            for aug in train_pipeline.augmentations:
                if hasattr(aug, "dataset") and aug.dataset is None:
                    aug.dataset = train_dataset
    elif use_dual_image:
        train_dataset = DualImageDataset(
            num_samples=data_config.get("train_samples", 100),
            image_size=image_size,
            num_classes=num_classes,
            transform=augmentation_pipeline,
        )
    else:
        train_dataset = DetectionDataset(
            num_samples=data_config.get("train_samples", 100),
            image_size=image_size,
            num_classes=num_classes,
            num_channels=num_channels,
            transform=augmentation_pipeline,
        )

    train_loader = create_dataloader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_pin_memory)

    # Create validation dataset
    val_loader = None
    if dataset_type == "coco":
        val_split = data_config.get("val_split", "val2017")
        val_samples = data_config.get("val_samples", None)
        if val_samples == 0:
            val_samples = None
        # Val pipeline: LetterBox + Format only (no augmentation)
        val_pipeline = AugmentationPipeline([
            LetterBox(new_shape=image_size, stride=32, scaleup=True),
            Format(normalize=False, bbox_format="xyxy"),
        ])
        val_dataset = COCODataset(
            data_root=data_root,
            split=val_split,
            image_size=image_size,
            num_classes=num_classes,
            transform=val_pipeline,
            max_samples=val_samples,
        )
        val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_pin_memory)
    else:
        val_samples = data_config.get("val_samples")
        if val_samples is not None and val_samples > 0:
            if use_dual_image:
                val_dataset = DualImageDataset(
                    num_samples=val_samples,
                    image_size=image_size,
                    num_classes=num_classes,
                    transform=augmentation_pipeline,
                )
            else:
                val_dataset = DetectionDataset(
                    num_samples=val_samples,
                    image_size=image_size,
                    num_classes=num_classes,
                    num_channels=num_channels,
                    transform=augmentation_pipeline,
                )
            val_loader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_pin_memory)

    return train_loader, val_loader
