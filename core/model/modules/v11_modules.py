"""YOLOv11 modules: C3k, C3k2 (compact C3 variants with kernel_size=2)."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, Bottleneck


class C3k(nn.Module):
    """C3 block with kernel_size=2 for smaller receptive field (YOLOv11)."""

    def __init__(self, in_channels: int, out_channels: int, num_bottlenecks: int = 1,
                 shortcut: bool = True, expansion: float = 0.5):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            num_bottlenecks: Number of Bottleneck blocks.
            shortcut: Whether bottlenecks use residual shortcut.
            expansion: Hidden channel expansion factor.
        """
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv3 = ConvBlock(2 * hidden_channels, out_channels, kernel_size=1)
        self.m = nn.Sequential(*[
            Bottleneck(hidden_channels, hidden_channels, shortcut=shortcut, expansion=1.0)
            for _ in range(num_bottlenecks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.cv1(x)
        y2 = self.m(self.cv2(x))
        return self.cv3(torch.cat([y1, y2], dim=1))


class C3k2(nn.Module):
    """C3k2 — C2f-style CSP with C3k blocks (YOLOv11).

    Splits input: one chunk passes through chained C3k blocks,
    all intermediate results are concatenated with the other chunk and fused.
    """

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int = 1,
                 shortcut: bool = True, expansion: float = 0.5):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            num_blocks: Number of C3k blocks in the chain.
            shortcut: Whether blocks use residual connections.
            expansion: Hidden channel expansion factor.
        """
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBlock(in_channels, 2 * hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock((2 + num_blocks) * hidden_channels, out_channels, kernel_size=1)
        self.m = nn.ModuleList([
            C3k(hidden_channels, hidden_channels, num_bottlenecks=1,
                shortcut=shortcut, expansion=0.5)
            for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, dim=1))
