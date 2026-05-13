"""Pose estimation head."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


@ModelRegistry.register_head("PoseHead")
class PoseHead(nn.Module):
    """Pose estimation head that predicts keypoints.

    Predicts 2D keypoints (x, y, visibility) for each person.
    """

    def __init__(self, in_channels_list, num_keypoints: int = 17):
        """
        Args:
            in_channels_list: Channel counts from neck features.
            num_keypoints: Number of keypoints to predict (default 17 for COCO).
        """
        super().__init__()
        self.num_keypoints = num_keypoints

        total_channels = sum(in_channels_list)
        self.fuse = nn.Sequential(
            ConvBlock(total_channels, 128, kernel_size=3),
            ConvBlock(128, 128, kernel_size=3),
            nn.Conv2d(128, num_keypoints * 3, kernel_size=1),  # x, y, visibility per keypoint
        )

    def forward(self, features):
        """Predict keypoints from multi-scale features.

        Args:
            features: List of feature maps from neck.

        Returns:
            Dict with 'keypoints' tensor.
        """
        target_size = features[0].shape[2:]
        upsampled = []
        for feat in features:
            if feat.shape[2:] != target_size:
                feat = nn.functional.interpolate(feat, size=target_size, mode="bilinear",
                                                  align_corners=False)
            upsampled.append(feat)

        fused = torch.cat(upsampled, dim=1)
        kpts = self.fuse(fused)  # (B, num_keypoints * 3, H, W)
        B = kpts.shape[0]
        kpts = kpts.view(B, self.num_keypoints, 3, *kpts.shape[2:])
        return {"keypoints": kpts}
