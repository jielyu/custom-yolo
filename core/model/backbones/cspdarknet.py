"""CSPDarknet backbone with automatic input channel adaptation."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock, Bottleneck, C3Block, SPPF
from core.model.registry import ModelRegistry


@ModelRegistry.register_backbone("CSPDarknet")
class CSPDarknet(nn.Module):
    """CSPDarknet backbone simplified for YOLO-style detection.

    Automatically adapts the first convolution layer to match `input_channels`.
    Outputs multi-scale features at strides 8, 16, 32.
    """

    def __init__(self, input_channels: int = 3, base_width: int = 8,
                 base_depth: int = 1):
        """
        Args:
            input_channels: Number of input channels (3 for RGB, 6 for dual, etc.).
            base_width: Base width multiplier controlling channel count.
            base_depth: Base depth multiplier controlling number of C3 blocks.
        """
        super().__init__()
        self.input_channels = input_channels

        w = base_width
        d = base_depth

        # Stem
        self.stem = ConvBlock(input_channels, 4 * w, kernel_size=6, stride=2, padding=2)

        # Stage 1: 640 -> 320 (stride 2) already done in stem
        # Stage 2: 320 -> 160 (stride 4)
        self.stage2 = nn.Sequential(
            ConvBlock(4 * w, 8 * w, kernel_size=3, stride=2),
            C3Block(8 * w, 8 * w, num_bottlenecks=d),
        )

        # Stage 3: 160 -> 80 (stride 8)
        self.stage3 = nn.Sequential(
            ConvBlock(8 * w, 16 * w, kernel_size=3, stride=2),
            C3Block(16 * w, 16 * w, num_bottlenecks=d * 2),
        )

        # Stage 4: 80 -> 40 (stride 16)
        self.stage4 = nn.Sequential(
            ConvBlock(16 * w, 32 * w, kernel_size=3, stride=2),
            C3Block(32 * w, 32 * w, num_bottlenecks=d * 2),
        )

        # Stage 5: 40 -> 20 (stride 32)
        self.stage5 = nn.Sequential(
            ConvBlock(32 * w, 64 * w, kernel_size=3, stride=2),
            C3Block(64 * w, 64 * w, num_bottlenecks=d),
            SPPF(64 * w, 64 * w),
        )

        self._out_channels = [16 * w, 32 * w, 64 * w]

    @property
    def out_channels(self):
        """Return output channel dimensions for each feature level (small, medium, large)."""
        return self._out_channels

    def forward(self, x: torch.Tensor):
        """Forward pass returning list of multi-scale features.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            List of feature maps at strides 8, 16, 32.
        """
        x = self.stem(x)      # stride 2
        x = self.stage2(x)    # stride 4
        p3 = self.stage3(x)   # stride 8  (small)
        p4 = self.stage4(p3)  # stride 16 (medium)
        p5 = self.stage5(p4)  # stride 32 (large)
        return [p3, p4, p5]
