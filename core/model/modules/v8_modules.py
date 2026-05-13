"""YOLOv8 modules: C2f (CSP Bottleneck with 2 convolutions)."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, Bottleneck


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions — used in YOLOv5/v8.

    Architecture: cv1 splits input, one chunk feeds bottleneck chain,
    all intermediate results + the other chunk are concatenated and fused by cv2.
    """

    def __init__(self, in_channels: int, out_channels: int, num_bottlenecks: int = 1,
                 shortcut: bool = True, expansion: float = 0.5):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            num_bottlenecks: Number of Bottleneck blocks in the chain.
            shortcut: Whether bottlenecks use residual shortcut.
            expansion: Channel expansion factor for hidden channels.
        """
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBlock(in_channels, 2 * hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock((2 + num_bottlenecks) * hidden_channels, out_channels, kernel_size=1)
        self.m = nn.ModuleList([
            Bottleneck(hidden_channels, hidden_channels, shortcut=shortcut,
                       expansion=1.0)
            for _ in range(num_bottlenecks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))  # y[0]: direct, y[1]: through bottlenecks
        for m in self.m:
            y.append(m(y[-1]))  # Chain bottlenecks on the last output
        return self.cv2(torch.cat(y, dim=1))
