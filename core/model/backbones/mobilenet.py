"""MobileNet backbone."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


class DepthwiseBlock(nn.Module):
    """Depthwise separable convolution block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.dw = ConvBlock(in_channels, in_channels, kernel_size=3, stride=stride,
                            groups=in_channels, activation="relu")
        self.pw = ConvBlock(in_channels, out_channels, kernel_size=1, activation="relu")

    def forward(self, x):
        return self.pw(self.dw(x))


@ModelRegistry.register_backbone("MobileNet")
class MobileNet(nn.Module):
    """MobileNet-inspired lightweight backbone outputting multi-scale features."""

    def __init__(self, input_channels: int = 3, base_width: int = 4):
        super().__init__()
        w = base_width

        self.stem = ConvBlock(input_channels, 4 * w, kernel_size=3, stride=2, activation="relu")

        self.stage2 = nn.Sequential(
            DepthwiseBlock(4 * w, 8 * w, stride=2),
            DepthwiseBlock(8 * w, 8 * w),
        )
        self.stage3 = nn.Sequential(
            DepthwiseBlock(8 * w, 16 * w, stride=2),
            DepthwiseBlock(16 * w, 16 * w),
        )
        self.stage4 = nn.Sequential(
            DepthwiseBlock(16 * w, 32 * w, stride=2),
            DepthwiseBlock(32 * w, 32 * w),
        )
        self.stage5 = nn.Sequential(
            DepthwiseBlock(32 * w, 64 * w, stride=2),
            DepthwiseBlock(64 * w, 64 * w),
        )

        self._out_channels = [16 * w, 32 * w, 64 * w]

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return [p3, p4, p5]
