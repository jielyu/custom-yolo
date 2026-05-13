"""Basic convolution building blocks: ConvBlock, Bottleneck, C3Block, SPPF."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Standard convolution block: Conv2d + BatchNorm + Activation."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = None, groups: int = 1,
                 activation: str = "silu"):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                              groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = self._get_activation(activation)

    @staticmethod
    def _get_activation(name: str) -> nn.Module:
        if name == "silu":
            return nn.SiLU(inplace=True)
        elif name == "relu":
            return nn.ReLU(inplace=True)
        elif name == "leaky_relu":
            return nn.LeakyReLU(0.1, inplace=True)
        elif name == "mish":
            return nn.Mish(inplace=True)
        else:
            raise ValueError(f"Unknown activation: {name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck block with optional shortcut."""

    def __init__(self, in_channels: int, out_channels: int, shortcut: bool = True,
                 groups: int = 1, expansion: float = 0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock(hidden_channels, out_channels, kernel_size=3, groups=groups)
        self.shortcut = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv1(x)
        out = self.cv2(out)
        if self.shortcut:
            out = out + x
        return out


class C3Block(nn.Module):
    """CSP Bottleneck with 3 convolutions (C3)."""

    def __init__(self, in_channels: int, out_channels: int, num_bottlenecks: int = 1,
                 shortcut: bool = True, groups: int = 1, expansion: float = 0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv3 = ConvBlock(2 * hidden_channels, out_channels, kernel_size=1)
        self.m = nn.Sequential(*[
            Bottleneck(hidden_channels, hidden_channels, shortcut, groups, 1.0)
            for _ in range(num_bottlenecks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.cv1(x)
        y2 = self.m(self.cv2(x))
        return self.cv3(torch.cat([y1, y2], dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) module."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__()
        hidden_channels = in_channels // 2
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock(hidden_channels * 4, out_channels, kernel_size=1)
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = F.max_pool2d(x, self.kernel_size, stride=1, padding=self.kernel_size // 2)
        y2 = F.max_pool2d(y1, self.kernel_size, stride=1, padding=self.kernel_size // 2)
        y3 = F.max_pool2d(y2, self.kernel_size, stride=1, padding=self.kernel_size // 2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))
