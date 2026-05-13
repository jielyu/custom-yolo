"""YOLOv8 anchor-free decoupled detection head."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


@ModelRegistry.register_head("YOLOv8DetectHead")
class YOLOv8DetectHead(nn.Module):
    """YOLOv8 anchor-free decoupled detection head.

    For each feature level, produces classification and bounding box regression
    through separate parallel branches (decoupled head).
    """

    def __init__(self, in_channels_list, num_classes: int = 80):
        """
        Args:
            in_channels_list: List of input channel counts from neck.
            num_classes: Number of object classes.
        """
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = 16  # DFL regression range

        # Intermediate channel for head branches
        self.hidden_channels = max(16, in_channels_list[0] // 4)

        # Regression branch: 2x 3x3 conv + 1x1 conv
        self.reg_branch = nn.ModuleList([
            nn.Sequential(
                ConvBlock(in_ch, self.hidden_channels, kernel_size=3),
                ConvBlock(self.hidden_channels, self.hidden_channels, kernel_size=3),
                nn.Conv2d(self.hidden_channels, 4 * self.reg_max, kernel_size=1),
            )
            for in_ch in in_channels_list
        ])

        # Classification branch: 2x 3x3 conv + 1x1 conv
        self.cls_branch = nn.ModuleList([
            nn.Sequential(
                ConvBlock(in_ch, self.hidden_channels, kernel_size=3),
                ConvBlock(self.hidden_channels, self.hidden_channels, kernel_size=3),
                nn.Conv2d(self.hidden_channels, num_classes, kernel_size=1),
            )
            for in_ch in in_channels_list
        ])

    def forward(self, features):
        """Predict bounding boxes and class scores for each feature level.

        Args:
            features: List of feature maps from neck.

        Returns:
            Dict with 'bbox_preds' and 'cls_preds' lists per scale.
        """
        bbox_preds = []
        cls_preds = []
        for feat, reg, cls in zip(features, self.reg_branch, self.cls_branch):
            bbox_preds.append(reg(feat))
            cls_preds.append(cls(feat))

        return {"bbox_preds": bbox_preds, "cls_preds": cls_preds}
