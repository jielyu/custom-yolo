"""YOLOv9 modules: RepNCSPELAN4 (inference-mode, no reparameterization)."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, Bottleneck


class RepNCSPELAN4(nn.Module):
    """RepNCSPELAN4 — YOLOv9 core module (inference-only, no reparameterization).

    Two parallel CSP-ELAN branches that are concatenated and fused.
    Uses standard ConvBlock + Bottleneck (no RepConv reparam for simplicity).
    """

    def __init__(self, in_channels: int, out_channels: int, bottleneck_channels: int = None,
                 num_bottlenecks: int = 1, shortcut: bool = True):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            bottleneck_channels: Hidden channels for bottleneck paths.
                Defaults to out_channels // 2.
            num_bottlenecks: Number of bottleneck blocks per branch.
            shortcut: Whether bottlenecks use residual connections.
        """
        super().__init__()
        if bottleneck_channels is None:
            bottleneck_channels = out_channels // 2

        bc = bottleneck_channels

        # Branch 1
        self.cv1 = ConvBlock(in_channels, bc, kernel_size=1)
        self.cv3 = ConvBlock(bc, bc, kernel_size=3)
        self.cv4 = ConvBlock(bc, bc, kernel_size=3)
        self.m1 = nn.Sequential(*[
            Bottleneck(bc, bc, shortcut=shortcut, expansion=1.0)
            for _ in range(num_bottlenecks)
        ])
        self.cv7 = ConvBlock(bc * 4, bc, kernel_size=1)

        # Branch 2
        self.cv2 = ConvBlock(in_channels, bc, kernel_size=1)
        self.cv5 = ConvBlock(bc, bc, kernel_size=3)
        self.cv6 = ConvBlock(bc, bc, kernel_size=3)
        self.m2 = nn.Sequential(*[
            Bottleneck(bc, bc, shortcut=shortcut, expansion=1.0)
            for _ in range(num_bottlenecks)
        ])
        self.cv8 = ConvBlock(bc * 4, bc, kernel_size=1)

        # Fusion
        self.cv9 = ConvBlock(bc * 2, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Branch 1
        x1 = self.cv1(x)
        x1_cv3 = self.cv3(x1)
        x1_cv4 = self.cv4(x1)
        x1_m = self.m1(x1)
        x1_concat = torch.cat([x1_cv3, x1_cv4, x1_m, x1], dim=1)
        x1_out = self.cv7(x1_concat)

        # Branch 2
        x2 = self.cv2(x)
        x2_cv5 = self.cv5(x2)
        x2_cv6 = self.cv6(x2)
        x2_m = self.m2(x2)
        x2_concat = torch.cat([x2_cv5, x2_cv6, x2_m, x2], dim=1)
        x2_out = self.cv8(x2_concat)

        # Fusion
        return self.cv9(torch.cat([x1_out, x2_out], dim=1))
