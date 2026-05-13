"""BiFPN (Bidirectional Feature Pyramid Network) neck."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


@ModelRegistry.register_neck("BiFPN")
class BiFPN(nn.Module):
    """BiFPN neck with weighted bidirectional feature fusion.

    Simplified from EfficientDet paper.
    """

    def __init__(self, in_channels_list, out_channels: int = 128, num_layers: int = 1):
        """
        Args:
            in_channels_list: List of input channel counts from backbone.
            out_channels: Desired output channel dimension.
            num_layers: Number of BiFPN layers.
        """
        super().__init__()
        self.out_channels = out_channels
        self.num_layers = num_layers
        num_levels = len(in_channels_list)

        # Input projections
        self.input_proj = nn.ModuleList([
            ConvBlock(in_ch, out_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])

        # BiFPN layers
        self.td_convs = nn.ModuleList()
        self.bu_convs = nn.ModuleList()
        for _ in range(num_layers):
            # Top-down convolutions (from top to second level)
            self.td_convs.append(nn.ModuleList([
                ConvBlock(out_channels, out_channels, kernel_size=3)
                for _ in range(num_levels - 1)
            ]))
            # Bottom-up convolutions (from second level to top)
            self.bu_convs.append(nn.ModuleList([
                ConvBlock(out_channels, out_channels, kernel_size=3)
                for _ in range(num_levels - 1)
            ]))

    def forward(self, features):
        """Fuse features with bidirectional pathway."""
        current = [proj(f) for proj, f in zip(self.input_proj, features)]

        for layer_idx in range(self.num_layers):
            td_convs = self.td_convs[layer_idx]
            bu_convs = self.bu_convs[layer_idx]

            # Top-down
            td_out = [current[-1]]  # Start from highest level
            for i in range(len(current) - 2, -1, -1):
                up = nn.functional.interpolate(td_out[0], size=current[i].shape[2:], mode="nearest")
                fused = current[i] + up
                td_out.insert(0, td_convs[i](fused))

            # Bottom-up
            bu_out = [td_out[0]]
            for i in range(len(td_out) - 1):
                up_size = td_out[i + 1].shape[2:]
                down = nn.functional.interpolate(bu_out[-1], size=up_size, mode="nearest")
                fused = td_out[i + 1] + down
                bu_out.append(bu_convs[i](fused))

            current = bu_out

        return current
