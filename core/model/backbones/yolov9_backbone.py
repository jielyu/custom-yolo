"""YOLOv9 backbone — GELAN-based design with RepNCSPELAN4 modules."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, SPPF
from core.model.modules.v9_modules import RepNCSPELAN4
from core.model.registry import ModelRegistry


@ModelRegistry.register_backbone("YOLOv9Backbone")
class YOLOv9Backbone(nn.Module):
    """YOLOv9 backbone using RepNCSPELAN4 (GELAN) modules.

    Outputs multi-scale features at strides 8, 16, 32.
    Supports optional PGI auxiliary branch (disabled by default for inference).
    """

    def __init__(self, input_channels: int = 3, width_multiple: float = 0.50,
                 depth_multiple: float = 0.33, use_aux_branch: bool = False):
        """
        Args:
            input_channels: Number of input channels.
            width_multiple: Channel width scaling factor.
            depth_multiple: Depth scaling factor.
            use_aux_branch: If True, include PGI auxiliary supervision branch.
        """
        super().__init__()
        self.input_channels = input_channels
        self.use_aux_branch = use_aux_branch

        def w(c):
            return int(c * width_multiple)

        def d(n):
            return max(1, int(n * depth_multiple))

        # Stem
        self.stem = ConvBlock(input_channels, w(64), kernel_size=3, stride=2)

        # Stage 2: stride 4
        self.stage2 = nn.Sequential(
            ConvBlock(w(64), w(128), kernel_size=3, stride=2),
            RepNCSPELAN4(w(128), w(128), bottleneck_channels=w(64),
                         num_bottlenecks=d(1)),
        )

        # Stage 3: stride 8 (output p3)
        self.stage3 = nn.Sequential(
            ConvBlock(w(128), w(256), kernel_size=3, stride=2),
            RepNCSPELAN4(w(256), w(256), bottleneck_channels=w(128),
                         num_bottlenecks=d(2)),
        )

        # Stage 4: stride 16 (output p4)
        self.stage4 = nn.Sequential(
            ConvBlock(w(256), w(512), kernel_size=3, stride=2),
            RepNCSPELAN4(w(512), w(512), bottleneck_channels=w(256),
                         num_bottlenecks=d(2)),
        )

        # Stage 5: stride 32 (output p5)
        self.stage5 = nn.Sequential(
            ConvBlock(w(512), w(1024), kernel_size=3, stride=2),
            RepNCSPELAN4(w(1024), w(1024), bottleneck_channels=w(512),
                         num_bottlenecks=d(1)),
            SPPF(w(1024), w(1024)),
        )

        self._out_channels = [w(256), w(512), w(1024)]

        # PGI auxiliary branch (optional, used during training)
        if use_aux_branch:
            self.aux_branch = nn.Sequential(
                ConvBlock(w(256), w(256), kernel_size=3, stride=2),
                ConvBlock(w(256), w(512), kernel_size=3, stride=2),
            )

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)

        if self.use_aux_branch:
            aux = self.aux_branch(p3)
            return [p3, p4, p5], aux

        return [p3, p4, p5]
