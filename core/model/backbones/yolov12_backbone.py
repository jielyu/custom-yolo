"""YOLOv12 backbone — CSPDarknet with AreaAttention blocks."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, C3Block, SPPF
from core.model.modules.v12_modules import AreaAttention
from core.model.registry import ModelRegistry


@ModelRegistry.register_backbone("YOLOv12Backbone")
class YOLOv12Backbone(nn.Module):
    """YOLOv12 backbone with AreaAttention replacing some convolution layers.

    Outputs multi-scale features at strides 8, 16, 32.
    """

    def __init__(self, input_channels: int = 3, width_multiple: float = 0.50,
                 depth_multiple: float = 0.33, area_kernel: int = 7):
        """
        Args:
            input_channels: Number of input channels.
            width_multiple: Channel width scaling factor.
            depth_multiple: Depth scaling factor.
            area_kernel: Kernel size for AreaAttention local region.
        """
        super().__init__()
        self.input_channels = input_channels

        def w(c):
            return int(c * width_multiple)

        def d(n):
            return max(1, int(n * depth_multiple))

        # Stem
        self.stem = ConvBlock(input_channels, w(64), kernel_size=3, stride=2)

        # Stage 2: stride 4 — uses C3Block with area attention
        self.stage2 = nn.Sequential(
            ConvBlock(w(64), w(128), kernel_size=3, stride=2),
            C3Block(w(128), w(128), num_bottlenecks=d(3)),
        )

        # Stage 3: stride 8 (output p3) — AreaAttention
        self.stage3 = nn.Sequential(
            ConvBlock(w(128), w(256), kernel_size=3, stride=2),
            AreaAttention(w(256), w(256), area_kernel=area_kernel),
            C3Block(w(256), w(256), num_bottlenecks=d(3)),
        )

        # Stage 4: stride 16 (output p4) — AreaAttention
        self.stage4 = nn.Sequential(
            ConvBlock(w(256), w(512), kernel_size=3, stride=2),
            AreaAttention(w(512), w(512), area_kernel=area_kernel),
            C3Block(w(512), w(512), num_bottlenecks=d(3)),
        )

        # Stage 5: stride 32 (output p5) — AreaAttention
        self.stage5 = nn.Sequential(
            ConvBlock(w(512), w(1024), kernel_size=3, stride=2),
            AreaAttention(w(1024), w(1024), area_kernel=area_kernel),
            C3Block(w(1024), w(1024), num_bottlenecks=d(3)),
            SPPF(w(1024), w(1024)),
        )

        self._out_channels = [w(256), w(512), w(1024)]

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return [p3, p4, p5]
