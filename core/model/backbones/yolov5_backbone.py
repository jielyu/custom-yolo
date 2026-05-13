"""YOLOv5 backbone — CSPDarknet variant with C3 blocks and 6x6 stem."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, C3Block, SPPF
from core.model.registry import ModelRegistry


@ModelRegistry.register_backbone("YOLOv5Backbone")
class YOLOv5Backbone(nn.Module):
    """YOLOv5 backbone with C3 blocks and SPPF.

    Outputs multi-scale features at strides 8, 16, 32.
    """

    def __init__(self, input_channels: int = 3, width_multiple: float = 0.50,
                 depth_multiple: float = 0.33):
        """
        Args:
            input_channels: Number of input channels (3 for RGB, 6 for dual).
            width_multiple: Channel width scaling factor.
            depth_multiple: Depth (number of blocks) scaling factor.
        """
        super().__init__()
        self.input_channels = input_channels

        def w(c):
            return int(c * width_multiple)

        def d(n):
            return max(1, int(n * depth_multiple))

        # Stem: 6x6 conv, stride 2
        self.stem = ConvBlock(input_channels, w(64), kernel_size=6, stride=2, padding=2)

        # Stage 2: stride 4
        self.stage2 = nn.Sequential(
            ConvBlock(w(64), w(128), kernel_size=3, stride=2),
            C3Block(w(128), w(128), num_bottlenecks=d(3)),
        )

        # Stage 3: stride 8 (output p3)
        self.stage3 = nn.Sequential(
            ConvBlock(w(128), w(256), kernel_size=3, stride=2),
            C3Block(w(256), w(256), num_bottlenecks=d(6)),
        )

        # Stage 4: stride 16 (output p4)
        self.stage4 = nn.Sequential(
            ConvBlock(w(256), w(512), kernel_size=3, stride=2),
            C3Block(w(512), w(512), num_bottlenecks=d(6)),
        )

        # Stage 5: stride 32 (output p5)
        self.stage5 = nn.Sequential(
            ConvBlock(w(512), w(1024), kernel_size=3, stride=2),
            C3Block(w(1024), w(1024), num_bottlenecks=d(3)),
            SPPF(w(1024), w(1024)),
        )

        self._out_channels = [w(256), w(512), w(1024)]

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x: torch.Tensor):
        x = self.stem(x)     # stride 2
        x = self.stage2(x)   # stride 4
        p3 = self.stage3(x)  # stride 8
        p4 = self.stage4(p3) # stride 16
        p5 = self.stage5(p4) # stride 32
        return [p3, p4, p5]
