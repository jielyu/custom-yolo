"""Segmentation head for mask prediction."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


@ModelRegistry.register_head("SegmentationHead")
class SegmentationHead(nn.Module):
    """Simple segmentation head for mask prediction.

    Upsamples features to produce per-pixel class predictions.
    """

    def __init__(self, in_channels_list, num_classes: int = 21):
        """
        Args:
            in_channels_list: Channel counts from neck features.
            num_classes: Number of segmentation classes.
        """
        super().__init__()
        total_channels = sum(in_channels_list)
        self.fuse = nn.Sequential(
            ConvBlock(total_channels, 128, kernel_size=3),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )

    def forward(self, features):
        """Fuse multi-scale features and predict segmentation masks.

        Args:
            features: List of feature maps from neck.

        Returns:
            Dict with 'masks' tensor.
        """
        # Upsample all features to the largest spatial size
        target_size = features[0].shape[2:]
        upsampled = []
        for feat in features:
            if feat.shape[2:] != target_size:
                feat = nn.functional.interpolate(feat, size=target_size, mode="bilinear",
                                                  align_corners=False)
            upsampled.append(feat)

        fused = torch.cat(upsampled, dim=1)
        masks = self.fuse(fused)
        return {"masks": masks}
