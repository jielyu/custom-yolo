"""YOLOv12 neck — PANet with AreaAttention + C3Block."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, C3Block
from core.model.modules.v12_modules import AreaAttention
from core.model.registry import ModelRegistry


@ModelRegistry.register_neck("YOLOv12Neck")
class YOLOv12Neck(nn.Module):
    """YOLOv12 PANet neck using AreaAttention + C3Block for feature refinement."""

    def __init__(self, in_channels_list, out_channels: int = 256, area_kernel: int = 7):
        """
        Args:
            in_channels_list: List of input channel counts from backbone.
            out_channels: Desired output channel dimension for each level.
            area_kernel: Kernel size for AreaAttention.
        """
        super().__init__()
        self.out_channels = out_channels
        num_levels = len(in_channels_list)

        # Top-down lateral connections
        self.td_lateral = nn.ModuleList([
            ConvBlock(in_ch, out_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])

        # Top-down smooth: AreaAttention + C3Block
        self.td_attn = nn.ModuleList([
            AreaAttention(out_channels * 2 if i < num_levels - 1 else out_channels,
                          out_channels, area_kernel=area_kernel)
            for i in range(num_levels)
        ])
        self.td_smooth = nn.ModuleList([
            C3Block(out_channels, out_channels)
            for _ in range(num_levels)
        ])

        # Bottom-up pathway
        self.bu_strides = nn.ModuleList([
            ConvBlock(out_channels, out_channels, kernel_size=3, stride=2)
            for _ in range(num_levels - 1)
        ])
        self.bu_attn = nn.ModuleList([
            AreaAttention(out_channels * 2, out_channels, area_kernel=area_kernel)
            for _ in range(num_levels - 1)
        ])
        self.bu_smooth = nn.ModuleList([
            C3Block(out_channels, out_channels)
            for _ in range(num_levels - 1)
        ])

    def forward(self, features):
        num = len(features)
        laterals = [l(f) for l, f in zip(self.td_lateral, features)]

        # Top-down pathway
        td_features = []
        current = laterals[-1]
        current = self.td_attn[-1](current)
        td_features.append(self.td_smooth[-1](current))
        for i in range(num - 2, -1, -1):
            current = nn.functional.interpolate(current, size=laterals[i].shape[2:],
                                                mode="nearest")
            current = torch.cat([laterals[i], current], dim=1)
            current = self.td_attn[i](current)
            current = self.td_smooth[i](current)
            td_features.append(current)
        td_features = td_features[::-1]

        # Bottom-up pathway
        outputs = [td_features[0]]
        current = td_features[0]
        for i in range(num - 1):
            current = self.bu_strides[i](current)
            current = torch.cat([current, td_features[i + 1]], dim=1)
            current = self.bu_attn[i](current)
            current = self.bu_smooth[i](current)
            outputs.append(current)

        return outputs
