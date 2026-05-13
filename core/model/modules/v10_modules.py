"""YOLOv10 modules: SCDown, CIB, C2fCIB."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.modules.attention import SEBlock


class SCDown(nn.Module):
    """Spatial-Channel Downsample — efficient stride-2 reduction.

    Two parallel branches: pointwise(s/2) + depthwise(s/2), concatenated
    then fused by 1x1 conv.
    """

    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels (will be split across branches).
        """
        super().__init__()
        branch_out = out_channels // 2

        # Branch 1: pointwise stride-2
        self.pw = nn.Conv2d(in_channels, branch_out, kernel_size=1, stride=2,
                            bias=False)
        self.pw_bn = nn.BatchNorm2d(branch_out)

        # Branch 2: depthwise stride-2
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2,
                            padding=1, groups=in_channels, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.dw_pw = nn.Conv2d(in_channels, branch_out, kernel_size=1, bias=False)
        self.dw_pw_bn = nn.BatchNorm2d(branch_out)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pw_out = self.act(self.pw_bn(self.pw(x)))
        dw_out = self.act(self.dw_bn(self.dw(x)))
        dw_out = self.act(self.dw_pw_bn(self.dw_pw(dw_out)))
        return torch.cat([pw_out, dw_out], dim=1)


class CIB(nn.Module):
    """Compact Inverted Block — efficient bottleneck with DW conv + SE.

    Structure: 1x1 expand → 3x3 DW → SE → 1x1 project + shortcut.
    """

    def __init__(self, in_channels: int, out_channels: int, expansion: float = 2.0,
                 shortcut: bool = True, se_reduction: int = 16):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            expansion: Channel expansion ratio for the inverted bottleneck.
            shortcut: Whether to add residual connection.
            se_reduction: Reduction ratio for SE attention.
        """
        super().__init__()
        hidden_channels = int(in_channels * expansion)

        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.dw = ConvBlock(hidden_channels, hidden_channels, kernel_size=3,
                            groups=hidden_channels)
        self.se = SEBlock(hidden_channels, reduction=se_reduction)
        self.cv2 = ConvBlock(hidden_channels, out_channels, kernel_size=1,
                             activation="silu" if shortcut else "silu")
        self.shortcut = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv1(x)
        out = self.dw(out)
        out = self.se(out)
        out = self.cv2(out)
        if self.shortcut:
            out = out + x
        return out


class C2fCIB(nn.Module):
    """C2f with Compact Inverted Blocks — YOLOv10 CSP module.

    Same structure as C2f but uses CIB blocks instead of Bottleneck.
    """

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int = 1,
                 expansion: float = 2.0, shortcut: bool = True):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            num_blocks: Number of CIB blocks in the chain.
            expansion: Expansion ratio for CIB blocks.
            shortcut: Whether CIB blocks use residual connections.
        """
        super().__init__()
        hidden_channels = int(out_channels * 0.5)
        self.cv1 = ConvBlock(in_channels, 2 * hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock((2 + num_blocks) * hidden_channels, out_channels, kernel_size=1)
        self.m = nn.ModuleList([
            CIB(hidden_channels, hidden_channels, expansion=expansion,
                shortcut=shortcut)
            for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, dim=1))
