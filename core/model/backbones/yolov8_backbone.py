"""YOLOv8 backbone — CSPDarknet variant with C2f blocks."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, SPPF
from core.model.modules.v8_modules import C2f
from core.model.registry import ModelRegistry


@ModelRegistry.register_backbone("YOLOv8Backbone")
class YOLOv8Backbone(nn.Module):
    """YOLOv8 backbone with C2f blocks and SPPF.

    Outputs multi-scale features at strides 8, 16, 32.
    """

    def __init__(self, input_channels: int = 3, width_multiple: float = 0.50,
                 depth_multiple: float = 0.33, max_channels: int = 1024):
        """
        Args:
            input_channels: Number of input channels (3 for RGB).
            width_multiple: Channel width scaling factor.
            depth_multiple: Depth scaling factor (controls num of C2f bottlenecks).
            max_channels: Upper bound for any channel count after width scaling.
        """
        super().__init__()
        self.input_channels = input_channels

        def w(c):
            return min(int(c * width_multiple), max_channels)

        def d(n):
            return max(1, int(n * depth_multiple))

        # Stem: 3x3 conv, stride 2
        self.stem = ConvBlock(input_channels, w(64), kernel_size=3, stride=2)

        # Stage 2: stride 4
        self.stage2 = nn.Sequential(
            ConvBlock(w(64), w(128), kernel_size=3, stride=2),
            C2f(w(128), w(128), num_bottlenecks=d(3), shortcut=True),
        )

        # Stage 3: stride 8 (output p3)
        self.stage3 = nn.Sequential(
            ConvBlock(w(128), w(256), kernel_size=3, stride=2),
            C2f(w(256), w(256), num_bottlenecks=d(6), shortcut=True),
        )

        # Stage 4: stride 16 (output p4)
        self.stage4 = nn.Sequential(
            ConvBlock(w(256), w(512), kernel_size=3, stride=2),
            C2f(w(512), w(512), num_bottlenecks=d(6), shortcut=True),
        )

        # Stage 5: stride 32 (output p5)
        self.stage5 = nn.Sequential(
            ConvBlock(w(512), w(1024), kernel_size=3, stride=2),
            C2f(w(1024), w(1024), num_bottlenecks=d(3), shortcut=True),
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
