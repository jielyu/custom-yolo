"""Feature Pyramid Network (FPN) neck."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


@ModelRegistry.register_neck("FPN")
class FPN(nn.Module):
    """Feature Pyramid Network neck.

    Takes multi-scale features from backbone and produces refined multi-scale features.
    """

    def __init__(self, in_channels_list, out_channels: int = 128):
        """
        Args:
            in_channels_list: List of input channel counts for each scale.
            out_channels: Output channels for each FPN level.
        """
        super().__init__()
        self.out_channels = out_channels

        # Lateral connections
        self.lateral_cons = nn.ModuleList([
            ConvBlock(in_ch, out_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])

        # Top-down smooth convolutions
        self.smooth_cons = nn.ModuleList([
            ConvBlock(out_channels, out_channels, kernel_size=3)
            for _ in range(len(in_channels_list))
        ])

    def forward(self, features):
        """Feature: top-down pathway.

        Args:
            features: List of feature maps from backbone (strides 8, 16, 32, etc.).

        Returns:
            List of refined feature maps in same order.
        """
        # Build top-down pathway
        laterals = [lateral(f) for lateral, f in zip(self.lateral_cons, features)]
        num = len(laterals)

        outputs = []
        prev = laterals[-1]
        outputs.append(self.smooth_cons[-1](prev))

        for i in range(num - 2, -1, -1):
            prev = F.interpolate(prev, size=laterals[i].shape[2:], mode="nearest")
            prev = laterals[i] + prev
            outputs.insert(0, self.smooth_cons[i](prev))

        return outputs
