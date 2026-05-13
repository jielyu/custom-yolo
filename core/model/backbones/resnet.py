"""ResNet backbone."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


class ResBlock(nn.Module):
    """Basic residual block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, kernel_size=3, stride=stride)
        self.conv2 = ConvBlock(out_channels, out_channels, kernel_size=3)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = ConvBlock(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        return self.conv2(self.conv1(x)) + self.shortcut(x)


@ModelRegistry.register_backbone("ResNet")
class ResNet(nn.Module):
    """Simplified ResNet backbone outputting multi-scale features."""

    def __init__(self, input_channels: int = 3, layers=(2, 2, 2, 2), base_width: int = 8):
        super().__init__()
        w = base_width
        self.in_planes = 4 * w

        self.stem = nn.Sequential(
            ConvBlock(input_channels, 4 * w, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.stage2 = self._make_layer(4 * w, 8 * w, layers[0], stride=1)
        self.stage3 = self._make_layer(8 * w, 16 * w, layers[1], stride=2)
        self.stage4 = self._make_layer(16 * w, 32 * w, layers[2], stride=2)
        self.stage5 = self._make_layer(32 * w, 64 * w, layers[3], stride=2)

        self._out_channels = [16 * w, 32 * w, 64 * w]

    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [ResBlock(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(ResBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return [p3, p4, p5]
