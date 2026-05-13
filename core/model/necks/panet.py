"""Path Aggregation Network (PANet) neck."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, C3Block
from core.model.registry import ModelRegistry


@ModelRegistry.register_neck("PANet")
class PANet(nn.Module):
    """Path Aggregation Network neck with top-down and bottom-up pathways."""

    def __init__(self, in_channels_list, out_channels: int = 128):
        """
        Args:
            in_channels_list: List of input channel counts from backbone.
            out_channels: Desired output channel dimension for each level.
        """
        super().__init__()
        self.out_channels = out_channels

        num_levels = len(in_channels_list)

        # Top-down pathway (lateral + upsample)
        self.td_lateral = nn.ModuleList([
            ConvBlock(in_ch, out_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])
        # td_smooth[i] for i < num_levels-1: receives concatenated features (2*out_channels)
        # td_smooth[-1]: receives only lateral features (out_channels)
        self.td_smooth = nn.ModuleList([
            C3Block(out_channels * 2, out_channels) if i < num_levels - 1
            else ConvBlock(out_channels, out_channels, kernel_size=3)
            for i in range(num_levels)
        ])

        # Bottom-up pathway (num_levels - 1 transitions)
        self.bu_strides = nn.ModuleList([
            ConvBlock(out_channels, out_channels, kernel_size=3, stride=2)
            for _ in range(num_levels - 1)
        ])
        self.bu_smooth = nn.ModuleList([
            C3Block(out_channels * 2, out_channels)
            for _ in range(num_levels - 1)
        ])

    def forward(self, features):
        """Feature refinement with top-down then bottom-up pathways."""
        num = len(features)

        # Top-down
        td_features = []
        laterals = [l(f) for l, f in zip(self.td_lateral, features)]

        current = laterals[-1]
        td_features.append(self.td_smooth[-1](current))

        for i in range(num - 2, -1, -1):
            current = nn.functional.interpolate(current, size=laterals[i].shape[2:], mode="nearest")
            current = torch.cat([laterals[i], current], dim=1)
            current = self.td_smooth[i](current)
            td_features.append(current)

        td_features = td_features[::-1]  # Reverse to original order

        # Bottom-up
        outputs = [td_features[0]]
        current = td_features[0]
        for i in range(num - 1):
            current = self.bu_strides[i](current)
            current = torch.cat([current, td_features[i + 1]], dim=1)
            current = self.bu_smooth[i](current)
            outputs.append(current)

        return outputs
