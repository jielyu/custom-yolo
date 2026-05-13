"""YOLOv12 modules: AreaAttention (simplified local area attention).

Uses group convolution + SE gating to approximate area-restricted attention,
avoiding the O(n^2) cost of full self-attention.
"""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.modules.attention import SEBlock


class AreaAttention(nn.Module):
    """Simplified Area Attention block for YOLOv12.

    Divides spatial feature map into local regions and applies
    depthwise convolution + SE gating to emulate area-restricted attention.
    """

    def __init__(self, in_channels: int, out_channels: int, area_kernel: int = 7,
                 se_reduction: int = 16, shortcut: bool = True):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            area_kernel: Kernel size defining the local area (e.g., 7 for 7x7 area).
            se_reduction: Reduction ratio for SE gating.
            shortcut: Whether to add residual connection.
        """
        super().__init__()
        self.shortcut = shortcut and in_channels == out_channels

        # Pre-norm projection
        self.cv1 = ConvBlock(in_channels, out_channels, kernel_size=1)

        # Local area mixing via group conv (each channel group sees local neighborhood)
        self.area_conv = nn.Conv2d(out_channels, out_channels, kernel_size=area_kernel,
                                   stride=1, padding=area_kernel // 2,
                                   groups=out_channels, bias=False)
        self.area_bn = nn.BatchNorm2d(out_channels)
        self.area_act = nn.SiLU(inplace=True)

        # Channel gating (SE-like — attention over channels)
        self.se = SEBlock(out_channels, reduction=se_reduction)

        # Output projection
        self.cv2 = ConvBlock(out_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.shortcut else None

        out = self.cv1(x)
        out = self.area_act(self.area_bn(self.area_conv(out)))
        out = self.se(out)
        out = self.cv2(out)

        if self.shortcut:
            out = out + identity
        return out
