"""YOLOv11 backbone — C3k2 blocks with optional SCDown."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, SPPF
from core.model.modules.v11_modules import C3k2
from core.model.modules.v10_modules import SCDown
from core.model.registry import ModelRegistry


@ModelRegistry.register_backbone("YOLOv11Backbone")
class YOLOv11Backbone(nn.Module):
    """YOLOv11 backbone with C3k2 blocks.

    Uses SCDown for deep stages to reduce computation.
    Outputs multi-scale features at strides 8, 16, 32.
    """

    def __init__(self, input_channels: int = 3, width_multiple: float = 0.50,
                 depth_multiple: float = 0.33):
        """
        Args:
            input_channels: Number of input channels.
            width_multiple: Channel width scaling factor.
            depth_multiple: Depth scaling factor (C3k2 blocks per stage).
        """
        super().__init__()
        self.input_channels = input_channels

        def w(c):
            return int(c * width_multiple)

        def d(n):
            return max(1, int(n * depth_multiple))

        # Stem
        self.stem = ConvBlock(input_channels, w(64), kernel_size=3, stride=2)

        # Stage 2: stride 4
        self.stage2 = nn.Sequential(
            ConvBlock(w(64), w(128), kernel_size=3, stride=2),
            C3k2(w(128), w(128), num_blocks=d(2), shortcut=True),
        )

        # Stage 3: stride 8 (output p3)
        self.stage3 = nn.Sequential(
            ConvBlock(w(128), w(256), kernel_size=3, stride=2),
            C3k2(w(256), w(256), num_blocks=d(2), shortcut=True),
        )

        # Stage 4: stride 16 (output p4) — SCDown for efficiency
        self.stage4 = nn.Sequential(
            SCDown(w(256), w(512)),
            C3k2(w(512), w(512), num_blocks=d(2), shortcut=True),
        )

        # Stage 5: stride 32 (output p5)
        self.stage5 = nn.Sequential(
            SCDown(w(512), w(1024)),
            C3k2(w(1024), w(1024), num_blocks=d(2), shortcut=True),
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
